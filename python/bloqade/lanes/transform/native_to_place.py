from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import bloqade.qubit as squin_qubit
from bloqade.analysis.validation.simple_nocloning import FlatKernelNoCloningValidation
from bloqade.native.dialects import gate as native_gate
from bloqade.native.upstream.squin2native import SquinToNative
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.rewrite.passes.callgraph import CallGraphPass
from bloqade.squin.rewrite.non_clifford_to_U3 import RewriteNonCliffordToU3
from kirin import passes, rewrite
from kirin.dialects.scf import scf2cf
from kirin.ir.method import Method
from kirin.rewrite.abc import RewriteRule
from kirin.validation import ValidationPass, ValidationSuite

from bloqade.lanes.analysis.code_blocks import CodeBlockWarning
from bloqade.lanes.arch.spec import ArchSpec
from bloqade.lanes.dialects import arch, place
from bloqade.lanes.dialects.arch import BindArchSpec
from bloqade.lanes.rewrite import circuit2place, clifford2native
from bloqade.lanes.rewrite.allocate_slots import AllocateSlots, has_slot_allocations
from bloqade.lanes.rewrite.eliminate_rz import EliminateRz
from bloqade.lanes.rewrite.initialize import _RewriteU3ToInitialize
from bloqade.lanes.rewrite.normalize_axis_angles import NormalizeGateAxisAngles
from bloqade.lanes.rewrite.resolve_code_blocks import (
    has_code_blocks,
    resolve_code_blocks,
    strip_code_blocks,
)
from bloqade.lanes.rewrite.steane_transversal import (
    RewriteSteaneStarRAxisConvention,
    RewriteSteaneTransversalCliffordAdjoints,
)
from bloqade.lanes.utils import raise_if_statements_outside_dialect_group
from bloqade.lanes.validation.address import get_validation
from bloqade.lanes.validation.code_block import get_code_block_validation
from bloqade.lanes.validation.const_address import ConstAddressValidation
from bloqade.lanes.validation.duplicate_address import DuplicateAddressValidation
from bloqade.lanes.validation.flat_block import FlatBlockValidation
from bloqade.lanes.validation.qubit_register import QubitRegisterValidation
from bloqade.lanes.validation.steane import SteaneLogicalValidation
from bloqade.lanes.validation.terminal_measure import (
    PhysicalTerminalMeasurementValidation,
)
from bloqade.lanes.validation.terminal_measurement import (
    SteaneTerminalMeasurementValidation,
)


@dataclass
class NativeToPlaceBase:
    """Template-method base for the squin-native → place compilation stage.

    Subclasses override up to five hooks; all other steps are shared:

    * ``_pre_native_rewrites(mt, out, no_raise)`` — called after ``out`` is
      created (dialect-extended copy of ``mt``) but before ``SquinToNative``.
      Default is a no-op.  Logical subclass runs ``ValidationSuite`` on ``mt``
      and applies callgraph rewrites to ``out``.

    * ``_squin_clifford_rules()`` — squin→squin rules run over the call graph
      as the last step before ``SquinToNative``.  The base implementation
      decomposes composite Cliffords into the neutral-atom gate set; the
      logical subclass appends the Steane transversal adjoint swap.

    * ``_post_unroll_rules(no_raise)`` — rules applied to the flat native IR, after
      ``AggressiveUnroll`` and after every validator, in the only window where
      the program is a flat block of ``native.gate`` statements.  Returned
      pre-wrapped in their traversal, as ``_squin_clifford_rules`` are.
      Default is no rules.  Logical subclass runs ``EliminateRz``, commuting
      ``Rz`` phase into later ``R`` gates instead of emitting it.

    * ``_post_unroll_validation(out)`` — called after ``AggressiveUnroll``,
      before ``ScfToCfRule``.  Default is a no-op.  Physical subclass runs
      ``PhysicalTerminalMeasurementValidation`` and
      ``FlatKernelNoCloningValidation``.

    * ``_lower_qubits(out)`` — called after the optional address/duplicate
      validation block.  Must be overridden: raises ``NotImplementedError``.
      Physical subclass runs ``RewriteQubitsToPinnedQubits`` +
      ``RewritePhysicalMeasure``; logical subclass runs the four initialize
      rewrites.

    The ``arch_spec`` field controls whether post-unroll address and duplicate
    validation runs (the ``if self.arch_spec is not None`` block).  Both
    ``PhysicalPipeline`` and ``LogicalPipeline`` always supply an
    ``arch_spec`` (defaulting to their respective Gemini arch specs), so this
    validation is unconditional for both pipelines.  Set ``arch_spec=None``
    only when constructing a ``NativeToPlaceBase`` subclass directly and
    you want to skip architecture-specific address validation. Constant-address
    validation always runs before lowering.
    """

    arch_spec: ArchSpec | None = field(default=None)

    def _pre_native_rewrites(self, mt: Method, out: Method, no_raise: bool) -> Method:
        return out

    def _squin_clifford_rules(self) -> list[RewriteRule]:
        """Squin→squin rules applied just before ``SquinToNative``.

        Composite Cliffords (H, CX, CY, Swap) are expanded here rather than
        inside the ``bloqade.native`` stdlib kernels, so that any rule appended
        by a subclass sees the individual sqrt(X)/sqrt(Y)/S layers the hardware
        will run instead of the opaque composite statement.
        """
        return [rewrite.Walk(clifford2native.DecomposeCliffordToNative())]

    def _post_unroll_rules(self, no_raise: bool) -> list[RewriteRule]:
        """Rules applied to the flat native IR, after unrolling.

        This is the only window where the program is a flat block of
        ``native.gate`` statements: ``AggressiveUnroll`` has run, and
        ``RewritePlaceOperations`` has not. Default is no rules.

        Rules are returned **already wrapped** in whatever traversal they
        need, exactly as ``_squin_clifford_rules`` returns them; the caller
        only chains them in order. Returning a bare rule here applies it once
        to the function statement instead of to every statement, and wrapping
        at the call site instead would double-walk a rule that arrives
        pre-wrapped -- shifting each ``R`` axis more than once, silently.

        ``no_raise`` is the pipeline's best-effort flag, passed on so a rule
        can degrade rather than raise. What degrading *means* is the rule's
        own business: ``EliminateRz`` writes its pending phase back out as
        ``Rz`` rather than skipping ahead, because skipping would leave the
        program half commuted and silently wrong.
        """
        return []

    def _post_unroll_validation(self, out: Method, no_raise: bool) -> None:
        pass

    def _lower_qubits(self, out: Method) -> None:
        raise NotImplementedError

    def emit(self, mt: Method, no_raise: bool = True) -> Method:
        out = mt.similar(mt.dialects.add(place))
        out = self._pre_native_rewrites(mt, out, no_raise)

        if self.arch_spec is not None:
            # Bind arch_spec on every arch-resolved statement (Loc, CzPartner) reachable
            # so const-prop resolves them during AggressiveUnroll.
            CallGraphPass(out.dialects, rewrite.Walk(BindArchSpec(self.arch_spec)))(out)

        if squin_clifford_rules := self._squin_clifford_rules():
            CallGraphPass(
                out.dialects,
                rewrite.Chain(*squin_clifford_rules),
                no_raise=no_raise,
            )(out)

        out = SquinToNative().emit(out, no_raise=no_raise)
        AggressiveUnroll(out.dialects, no_raise=no_raise).fixpoint(out)

        self._post_unroll_validation(out, no_raise)

        rewrite.Walk(scf2cf.ScfToCfRule()).rewrite(out.code)
        rewrite.Walk(circuit2place.HoistConstants()).rewrite(out.code)

        # NewAt must be lowerable even without an architecture or decorator validation.
        validators: list[type[ValidationPass]] = [ConstAddressValidation]
        if self.arch_spec is not None:
            validators.extend(
                [DuplicateAddressValidation, get_validation(self.arch_spec)]
            )
        ValidationSuite(validators).validate(out).raise_if_invalid()

        # After every validator, so a kernel that is invalid for some unrelated
        # reason still reports that reason rather than whatever these rules
        # happen to trip over first. Still before _lower_qubits, which rewrites
        # qubits into the place dialect and ends the native window.
        if post_unroll_rules := self._post_unroll_rules(no_raise):
            # A rule here may carry physical, time-ordered state -- EliminateRz
            # tracks accumulated Z rotation per atom, which persists for the
            # whole shot and only means anything read in execution order. Walk
            # supplies that order within a block and nowhere else, so the flat
            # shape is a correctness precondition, not a convenience.
            #
            # It is checked here, and not inside the rule, because a rule
            # cannot catch it in time: Walk reaches a nested function's region
            # before the statement owning it, so by the time a handler could
            # object, the state it would report has already been reset. And
            # neither hazard yields broken-looking output -- just a different
            # circuit, off by phases a Z-basis measurement cannot see.
            #
            # Under no_raise, skip the rules rather than run them on IR they
            # cannot model: a silently wrong circuit is worse than an
            # un-optimised one.
            shape = ValidationSuite(
                [FlatBlockValidation, QubitRegisterValidation]
            ).validate(out)
            if not no_raise:
                shape.raise_if_invalid()
            if shape.is_valid:
                rewrite.Chain(*post_unroll_rules).rewrite(out.code)

        self._lower_qubits(out)

        rewrite.Walk(circuit2place.RewritePlaceOperations()).rewrite(out.code)
        rewrite.Walk(
            rewrite.Chain(
                rewrite.DeadCodeElimination(),
                rewrite.CommonSubexpressionElimination(),
            )
        ).rewrite(out.code)
        out = out.similar(out.dialects.discard(native_gate).discard(squin_qubit))
        passes.TypeInfer(out.dialects, no_raise=no_raise)(out)

        if not no_raise:
            # verify() does not police dialect-group membership, so a gate or
            # qubit statement the rewrites above missed would slip through the
            # discard() and only fail lazily downstream. Check it explicitly.
            raise_if_statements_outside_dialect_group(out, type(self).__name__)
            out.verify()
            out.verify_type()

        return out


@dataclass
class NativeToPlace(NativeToPlaceBase):
    """Neutral squin -> place lowering.

    No logical-initialize rewrites and no physical pinned-qubit lowering — the
    "generic" path that reproduces the legacy ``upstream.NativeToPlace(
    logical_initialize=False)`` behavior. ``arch_spec`` defaults to ``None`` so
    the post-unroll address/duplicate validation block is skipped (as the legacy
    generic path did). Used by the entropy-trace visualizer and by callers that
    want a plain squin->place lowering.
    """

    def _lower_qubits(self, out: Method) -> None:
        if count := strip_code_blocks(out):
            warnings.warn(
                f"{type(self).__name__} does not support code blocks; ignoring "
                f"{count} code_block.register call(s). Use PhysicalNativeToPlace "
                "(PhysicalPipeline) to honor them.",
                CodeBlockWarning,
                stacklevel=2,
            )
        rewrite.Walk(circuit2place.InitializeNewQubits()).rewrite(out.code)


@dataclass
class PhysicalNativeToPlace(NativeToPlaceBase):
    use_code_blocks: bool = True
    """Honor ``code_block.register``. With False, registrations are dropped with
    one ``CodeBlockWarning`` and compilation matches a kernel without them."""
    slots: list[list[tuple[int, int, int]]] | None = None

    def _pre_native_rewrites(self, mt: Method, out: Method, no_raise: bool) -> Method:
        # Inline helpers and expose constant slot lists before expansion. Later
        # unrolling resolves Loc and all indexing into the nested qubit lists.
        if has_slot_allocations(out):
            # Slot expansion introduces architecture queries and pinned allocations.
            out = out.similar(out.dialects.add(arch))
            AggressiveUnroll(out.dialects, no_raise=no_raise).fixpoint(out)
            rewrite.Walk(AllocateSlots(self.slots, self.arch_spec)).rewrite(out.code)
        return out

    def _post_unroll_validation(self, out: Method, no_raise: bool) -> None:
        self._validate_code_blocks(out, no_raise)
        if no_raise:
            return
        # No-cloning runs here, on the flat native IR, rather than on the
        # source kernel as LogicalNativeToPlace does: the upstream pass only
        # sees gates in a flat kernel, and a plain @squin.kernel keeps every
        # gate behind a stdlib invoke until AggressiveUnroll. It covers native
        # R/Rz/CZ through the impls bloqade-circuit registers for them
        # (QuEraComputing/bloqade-circuit#926), plus the squin statements that
        # survive SquinToNative, i.e. noise channels.
        suite = ValidationSuite(
            [PhysicalTerminalMeasurementValidation, FlatKernelNoCloningValidation]
        )
        suite.validate(out).raise_if_invalid()

    def _validate_code_blocks(self, out: Method, no_raise: bool) -> None:
        """Validate registrations, or drop them all with one warning.

        Runs before ``_lower_qubits``, while allocations are still
        ``qubit.new`` / ``new_at`` and pins are compile-time constants. Under
        ``no_raise`` an invalid registration drops every block rather than
        failing: an unblocked layout is better than a wrongly blocked one.
        """
        if not has_code_blocks(out):
            return
        if not self.use_code_blocks:
            count = strip_code_blocks(out)
            warnings.warn(
                f"use_code_blocks=False: ignoring {count} code_block.register "
                "call(s).",
                CodeBlockWarning,
                stacklevel=3,
            )
            return
        sites_per_word = (
            None
            if self.arch_spec is None
            else len(self.arch_spec.words[0].site_indices)
        )
        result = ValidationSuite([get_code_block_validation(sites_per_word)]).validate(
            out
        )
        if result.is_valid:
            return
        if not no_raise:
            result.raise_if_invalid()
        reasons = "; ".join(
            str(err.args[0]) for errs in result.errors.values() for err in errs
        )
        count = strip_code_blocks(out)
        warnings.warn(
            f"invalid code blocks, ignoring all {count} code_block.register "
            f"call(s): {reasons}",
            CodeBlockWarning,
            stacklevel=3,
        )

    def _lower_qubits(self, out: Method) -> None:
        rewrite.Walk(circuit2place.RewriteQubitsToPinnedQubits()).rewrite(out.code)
        rewrite.Walk(circuit2place.RewritePhysicalMeasure()).rewrite(out.code)
        resolve_code_blocks(out)


@dataclass
class LogicalNativeToPlace(NativeToPlaceBase):
    transversal_rewrite: bool = False

    def _pre_native_rewrites(self, mt: Method, out: Method, no_raise: bool) -> Method:
        validator = ValidationSuite(
            [
                SteaneLogicalValidation,
                SteaneTerminalMeasurementValidation,
                FlatKernelNoCloningValidation,
            ]
        )
        result = validator.validate(mt)
        if not result.is_valid and not no_raise:
            result.raise_if_invalid()

        rules: list[RewriteRule] = [
            rewrite.Walk(RewriteNonCliffordToU3()),
            rewrite.Walk(_RewriteU3ToInitialize()),
        ]
        CallGraphPass(mt.dialects, rewrite.Chain(*rules))(out)
        return out

    def _squin_clifford_rules(self) -> list[RewriteRule]:
        rules = super()._squin_clifford_rules()
        if self.transversal_rewrite:
            # For [[7,1,3]] Steane code, logical sqrt-X and sqrt-Z are implemented
            # as transversal sqrt-X-adj and sqrt-Z-adj, respectively.
            #
            # This has to run *after* the Clifford decomposition above, not in
            # _pre_native_rewrites: squin.cy's two sqrt(X) layers do not exist
            # as statements until CY has been expanded, so flipping earlier
            # leaves logical CY as Zbar(control) . CY
            # (QuEraComputing/bloqade-internal#404).
            rules.append(rewrite.Walk(RewriteSteaneTransversalCliffordAdjoints()))
            # StarR's axis is logical; EliminateRz shifts it in the physical
            # frame convention the line above establishes. Negating it here
            # puts it in that convention (see the rule's docstring).
            rules.append(rewrite.Walk(RewriteSteaneStarRAxisConvention()))
        return rules

    def _post_unroll_rules(self, no_raise: bool) -> list[RewriteRule]:
        return [
            rewrite.Walk(EliminateRz(no_raise=no_raise)),
            # After EliminateRz, which is what grows the angles, and before
            # the CSE below, which is what turns equal angles back into one
            # shared SSA value.
            rewrite.Walk(NormalizeGateAxisAngles()),
        ]

    def _lower_qubits(self, out: Method) -> None:
        rewrite.Walk(circuit2place.RewriteInitializeToLogicalInitialize()).rewrite(
            out.code
        )
        rewrite.Walk(circuit2place.RewriteLogicalInitializeToNewLogical()).rewrite(
            out.code
        )
        rewrite.Walk(circuit2place.CleanUpLogicalInitialize()).rewrite(out.code)
        rewrite.Walk(circuit2place.InitializeNewQubits()).rewrite(out.code)
