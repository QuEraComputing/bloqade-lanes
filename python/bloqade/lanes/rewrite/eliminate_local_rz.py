"""EliminateLocalRz: remove ``Rz`` from move programs by phase commutation.

The move-dialect counterpart of the native ``EliminateRz``, and its
replacement in the pipelines. Every ``move.LocalRz`` and ``move.GlobalRz`` is
deleted; its angle is carried forward as a pending Z *frame* on the atoms it
acted on, and absorbed into the axis angle of each later ``LocalR`` /
``GlobalR`` / ``StarR`` those atoms take part in::

    R(phi, theta) . Rz(alpha) = Rz(alpha) . R(phi - alpha, theta)
    CZ . Rz(alpha)            = Rz(alpha) . CZ

Working at the move level rather than the native one buys two things. Frames
are per *physical atom* after the transversal rewrite, so a phase on part of a
Steane block -- the STAR gadget's ``LocalRz`` on 3 of 7 sites -- is modelled
rather than left behind. And frames are keyed by atom, following each one
through ``move.Move``, so the identity holds on the atoms the hardware
actually pulses.

The work is split three ways. ``PhaseFrameAnalysis`` computes the frame on
every ``State`` value and, in program order, asks a ``FrameConflictPolicy``
what to do wherever an ``R`` gate's atoms disagree: split the gate into one
``LocalR`` per phase, or drain the phases as ``LocalRz`` first. This module
then applies what the analysis recorded, without reading the analysis back off
operands it has already rewired.

The leftover frame is dropped on every atom a Z-basis measurement reads, and
on every atom still pending when the state chain terminates (an unmeasured
atom at the end of the shot is never observed, so a local phase on it cannot
change any outcome). A program whose state chain does not terminate -- a
fragment whose state carries on elsewhere -- has its residual written back as
``LocalRz`` at the end, which is exact.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import ClassVar

from kirin import ir, passes, rewrite, types
from kirin.dialects import py
from kirin.rewrite.abc import RewriteResult

from bloqade.lanes.analysis.atom import AtomInterpreter
from bloqade.lanes.analysis.phase_frame import (
    FrameConflictPolicy,
    FrameGroup,
    Phase,
    PhaseFrame,
    PhaseFrameAnalysis,
    PhaseFrameError,
    PhaseFrameUntracked,
    SplitConflicts,
)
from bloqade.lanes.analysis.phase_frame.analysis import is_state
from bloqade.lanes.arch.spec import ArchSpec
from bloqade.lanes.dialects import move
from bloqade.lanes.utils import constant_float

__all__ = ["EliminateLocalRz", "PhaseFrameError"]


@dataclass
class _Plan:
    """What the analysis decided, captured before the IR changes."""

    code: ir.Statement
    block: ir.Block
    analysis: PhaseFrameAnalysis
    residual: tuple[FrameGroup, ...]
    """``LocalRz`` that write back the frame left on the final state, when the
    state chain does not terminate in a measurement. Empty otherwise."""


@dataclass
class EliminateLocalRz(passes.Pass):
    """Delete every ``LocalRz``/``GlobalRz`` in a move program.

    **Preconditions.** A single-block callable region (the pipelines' move IR
    always is), and an ``arch_spec`` that matches the program's address space
    -- the physical spec for post-transversal IR, the logical one before it.

    **Exactness.** Every rewrite is an identity on the physical circuit, up to
    a global phase. The only thing given up is the residual frame at
    measurement, which is diagonal and so invisible to a Z-basis readout; set
    ``flush_residual`` to keep it.

    Run it once per program: a second run finds nothing to do under the
    default policy, and with ``DrainConflicts`` it re-derives the same drains.
    """

    name: ClassVar[str] = "eliminate_local_rz"

    arch_spec: ArchSpec = field(kw_only=True)
    """Resolves lanes and zones for the atom analysis."""

    policy: FrameConflictPolicy = field(default_factory=SplitConflicts, kw_only=True)
    """Splits or drains an ``R`` whose atoms carry different phases."""

    flush_residual: bool = field(default=False, kw_only=True)
    """Write the leftover frame back out as ``LocalRz`` instead of dropping it.

    Off in production: the residual is diagonal and readout is in the Z basis,
    so emitting it would put back pulses for no observable gain. On, the
    emitted program equals the input exactly, which makes the commutation
    checkable against a statevector: a dropped residual is indistinguishable
    from a sign error in the commutation, since both show up only as a Z-type
    difference a Z-basis measurement cannot see.
    """

    # Inherited ``no_raise`` (default True): when the analysis cannot model the
    # program, skip the pass rather than raise; when it meets a barrier, drain
    # the frame there rather than raise, and if the atom analysis cannot
    # follow the state past it, leave everything after it as written. All
    # three fallbacks are exact.

    def unsafe_run(self, mt: ir.Method) -> RewriteResult:
        try:
            plan = self._plan(mt)
        except Exception as error:
            if not self.no_raise:
                raise
            warnings.warn(
                f"Rz elimination skipped, so the program keeps its Rz: {error}",
                UserWarning,
                stacklevel=2,
            )
            return RewriteResult()

        if plan.analysis.barriers and not self.no_raise:
            node, reason = next(iter(plan.analysis.barriers.items()))
            others = len(plan.analysis.barriers) - 1
            if others:
                reason += f" ({others} more statement(s) like this)"
            raise PhaseFrameError(node, reason)

        return self._apply(plan)

    # -- analysis -----------------------------------------------------------

    def _plan(self, mt: ir.Method) -> _Plan:
        region = mt.callable_region
        if len(region.blocks) != 1:
            raise PhaseFrameError(
                mt.code,
                "Rz elimination needs a single-block program: frames are carried "
                f"in execution order, and this one has {len(region.blocks)} blocks",
            )
        (block,) = region.blocks

        atom_frame, _ = AtomInterpreter(mt.dialects, arch_spec=self.arch_spec).run(mt)
        analysis = PhaseFrameAnalysis(
            mt.dialects,
            atom_entries=atom_frame.entries,
            policy=self.policy,
            flush_residual=self.flush_residual,
        )
        phase_frame, _ = analysis.run(mt)

        residual: tuple[FrameGroup, ...] = ()
        if (tail := self._open_tail(block)) is not None:
            frame = phase_frame.get(tail)
            if isinstance(frame, PhaseFrame):
                residual = analysis.drain_groups(
                    frame, analysis.atoms_of(tail, mt.code)
                )
            elif not isinstance(frame, PhaseFrameUntracked):
                # Untracked has nothing pending; anything else is a bug.
                raise PhaseFrameError(mt.code, "no Z frame reached the final state")

        return _Plan(mt.code, block, analysis, residual)

    @staticmethod
    def _open_tail(block: ir.Block) -> ir.SSAValue | None:
        """The last state of ``block``'s chain, or ``None`` if a measurement ends it."""
        tail: ir.SSAValue | None = None
        for stmt in block.stmts:
            consumes = stmt.get_trait(move.ConsumesState)
            if consumes is not None and consumes.terminates:
                tail = None
            emits = stmt.get_trait(move.EmitsState)
            if emits is not None:
                tail = emits.get_state_result(stmt)
        return tail

    # -- rewrite ------------------------------------------------------------

    def _apply(self, plan: _Plan) -> RewriteResult:
        analysis = plan.analysis
        changed = False

        for stmt in list(plan.block.stmts):
            if (drained := analysis.drains.get(stmt)) is not None:
                self._drain_before(stmt, drained)
                changed = True

            if stmt in analysis.absorbed:
                assert isinstance(stmt, (move.LocalRz, move.GlobalRz))
                self._delete_state_stmt(stmt)
                changed = True
            elif (groups := analysis.gates.get(stmt)) is not None:
                assert isinstance(stmt, (move.LocalR, move.GlobalR, move.StarR))
                self._shift(stmt, groups)
                changed = True

        if plan.residual:
            # Found again rather than taken from the plan: when the program
            # ends on an Rz, the state the plan saw last was deleted above.
            tail = self._open_tail(plan.block)
            assert tail is not None, "the rewrite never terminates a state chain"
            self._flush_after(tail, plan.residual, plan.block)
            changed = True

        if changed:
            rewrite.Fixpoint(
                rewrite.Walk(
                    rewrite.Chain(
                        rewrite.DeadCodeElimination(),
                        rewrite.CommonSubexpressionElimination(),
                    )
                )
            ).rewrite(plan.code)
        return RewriteResult(has_done_something=changed)

    @staticmethod
    def _delete_state_stmt(stmt: move.StatefulStatement) -> None:
        """Unlink ``stmt`` from the state chain and delete it.

        Its ``Store`` now stores the state ``stmt`` consumed. It goes only
        where it follows a ``Store`` of that same state with nothing but pure
        statements between -- as after ``PlaceToMove``, which stores every
        state it emits -- since it then repeats that store. Anywhere else it
        is kept: a ``Store`` of some other state in between would otherwise
        be what a later ``Load`` sees.
        """
        stores = [
            use.stmt for use in stmt.result.uses if isinstance(use.stmt, move.Store)
        ]
        stmt.result.replace_by(stmt.current_state)
        stmt.delete()
        for store in stores:
            prev = store.prev_stmt
            while prev is not None and prev.has_trait(ir.Pure):
                prev = prev.prev_stmt
            if (
                isinstance(prev, move.Store)
                and prev.current_state is store.current_state
            ):
                store.delete()

    def _drain_before(self, stmt: ir.Statement, groups: Sequence[FrameGroup]) -> None:
        """Emit ``groups`` as ``LocalRz`` just before ``stmt``, on its input state."""
        index = next(i for i, arg in enumerate(stmt.args) if is_state(arg))
        state = self._emit_rz(stmt.args[index], groups, stmt)
        stmt.args.set_item(index, state)

    def _flush_after(
        self, tail: ir.SSAValue, groups: Sequence[FrameGroup], block: ir.Block
    ) -> None:
        """Emit ``groups`` as ``LocalRz`` on ``tail`` and make every later use see them."""
        uses = list(tail.uses)
        owner = tail.owner
        if isinstance(owner, ir.Statement):
            anchor = owner.next_stmt
        else:
            anchor = block.first_stmt
        assert anchor is not None, "a state's producer is never the block terminator"
        state = self._emit_rz(tail, groups, anchor)
        for use in uses:
            use.stmt.args.set_item(use.index, state)

    def _emit_rz(
        self,
        state: ir.SSAValue,
        groups: Sequence[FrameGroup],
        before: ir.Statement,
    ) -> ir.SSAValue:
        for group in groups:
            rz = move.LocalRz(
                state,
                self._phase_value(group.phase, before),
                location_addresses=group.locations,
            )
            rz.insert_before(before)
            state = rz.result
        return state

    def _shift(
        self,
        stmt: move.LocalR | move.GlobalR | move.StarR,
        groups: Sequence[FrameGroup],
    ) -> None:
        if len(groups) == 1:
            # Every atom carries the same phase, so only the axis moves. Swap
            # that one operand in place; a GlobalR stays global.
            (group,) = groups
            shifted = self._shifted_axis(stmt.axis_angle, group.phase, stmt)
            stmt.args.set_item(stmt.args.get_slice("axis_angle").start, shifted)
            return

        # Phases disagree, and one pulse cannot carry two axes: one gate per
        # group. A GlobalR comes back as LocalR covering every occupied site;
        # a StarR stays a StarR with its support.
        state = stmt.current_state
        for group in groups:
            axis = self._shifted_axis(stmt.axis_angle, group.phase, stmt)
            if isinstance(stmt, move.StarR):
                gate: move.StatefulStatement = move.StarR(
                    state,
                    axis,
                    stmt.rotation_angle,
                    location_addresses=group.locations,
                    qubit_indices=stmt.qubit_indices,
                )
            else:
                gate = move.LocalR(
                    state,
                    axis,
                    stmt.rotation_angle,
                    location_addresses=group.locations,
                )
            gate.insert_before(stmt)
            state = gate.result
        stmt.result.replace_by(state)
        stmt.delete()

    # -- angle arithmetic ----------------------------------------------------

    @staticmethod
    def _emit(stmt: ir.Statement, before: ir.Statement) -> ir.SSAValue:
        stmt.insert_before(before)
        result = stmt.results[0]
        result.type = types.Float
        return result

    def _constant(self, value: Fraction, before: ir.Statement) -> ir.SSAValue:
        return self._emit(py.Constant(float(value)), before)

    def _symbol_term(
        self, value: ir.SSAValue, count: int, before: ir.Statement
    ) -> ir.SSAValue:
        if count == 1:
            return value
        return self._emit(
            py.Mult(self._constant(Fraction(count), before), value), before
        )

    def _phase_value(self, phase: Phase, before: ir.Statement) -> ir.SSAValue:
        """``phase`` as an SSA value, for a re-emitted ``LocalRz``."""
        total = None
        if phase.constant or phase.is_constant:
            total = self._constant(phase.constant, before)
        for value, count in phase.symbols:
            term = self._symbol_term(value, count, before)
            total = term if total is None else self._emit(py.Add(total, term), before)
        assert total is not None
        return total

    def _shifted_axis(
        self, axis: ir.SSAValue, phase: Phase, before: ir.Statement
    ) -> ir.SSAValue:
        """``axis - phase`` as an SSA value.

        Constant parts are folded at compile time and reduced mod 1, which is
        an identity for an axis angle (period one turn). That keeps axes from
        growing with circuit depth and lets CSE merge equal ones. A symbolic
        part stays symbolic: nothing here can read its value, and wrapping it
        in a ``py.Mod`` would be opaque to CSE anyway.
        """
        if phase.is_zero:
            return axis
        literal = constant_float(axis)
        if literal is not None:
            result = self._constant((Fraction(literal) - phase.constant) % 1, before)
        elif phase.constant:
            result = self._emit(
                py.Sub(axis, self._constant(phase.constant, before)), before
            )
        else:
            result = axis
        for value, count in phase.symbols:
            result = self._emit(
                py.Sub(result, self._symbol_term(value, count, before)), before
            )
        return result
