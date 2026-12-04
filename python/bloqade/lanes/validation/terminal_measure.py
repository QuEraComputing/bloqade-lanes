"""Terminal-measurement validation for physical Gemini programs (post-unroll).

``PhysicalTerminalMeasurementValidation`` checks that the unrolled squin kernel
allocates no more than 80 qubits, has exactly one ``qubit.stmts.Measure``
statement, that the statement measures every allocated qubit exactly once, and
that no gate follows it.

Run this after ``SquinToNative`` + ``AggressiveUnroll`` so that
``qubit.stmts.New`` and ``qubit.stmts.Measure`` are present as direct IR
statements rather than Invokes.

The ``_PhysicalTerminalMeasurementAnalysis`` Forward pass accumulates a
``measure_count`` on the interpreter; the per-statement impls are registered in
this module under the key
``"lanes.validate.physical.terminal_measure"``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import bloqade.qubit as qubit
from bloqade.analysis import address
from bloqade.analysis.address.lattice import AddressQubit, AddressReg, PartialIList
from bloqade.native.dialects import gate as native_gate
from bloqade.squin import gate as squin_gate
from kirin import interp as _interp, ir
from kirin.analysis import Forward, ForwardFrame
from kirin.lattice import EmptyLattice
from kirin.validation import ValidationPass

MAX_PHYSICAL_QUBITS = 80


def _collect_qubit_ids(addr: address.Address) -> list[int]:
    """Recursively collect all qubit IDs from an Address lattice value.

    Returns a list, not a set, so a qubit listed more than once stays visible
    to the caller.
    """
    if isinstance(addr, AddressQubit):
        return [addr.data]
    if isinstance(addr, AddressReg):
        return list(addr.data)
    if isinstance(addr, PartialIList):
        return [qid for elem in addr.data for qid in _collect_qubit_ids(elem)]
    raise ValueError(f"Unhandled Address type: {type(addr)}")


def _format_ids(ids: list[int]) -> str:
    return ", ".join(map(str, ids))


@dataclass
class _PhysicalTerminalMeasurementAnalysis(Forward[EmptyLattice]):
    """Forward dataflow pass that validates the physical terminal measurement.

    ``measure_count`` accumulates across the walk via the impl registered in
    this module.
    """

    keys = ("lanes.validate.physical.terminal_measure",)
    lattice = EmptyLattice

    address_frame: ForwardFrame
    total_qubits: int
    measure_count: int = field(init=False, default=0)

    def check_gate_after_measure(self, stmt: ir.Statement) -> None:
        """Report ``stmt`` if the terminal measurement has already been seen.

        The terminal measure must consume every allocated qubit, so any gate
        evaluated after it acts on a measured qubit, whichever qubit it names.
        """
        if self.measure_count > 0:
            self.add_validation_error(
                stmt,
                ir.ValidationError(
                    stmt,
                    f"Gate {stmt.name} is applied after the terminal measurement; "
                    "no gates are allowed after the terminal measure in physical "
                    "circuits.",
                ),
            )

    def eval_fallback(self, frame: ForwardFrame, node: ir.Statement):
        return tuple(self.lattice.bottom() for _ in node.results)

    def method_self(self, method: ir.Method) -> EmptyLattice:
        return self.lattice.bottom()


@dataclass
class PhysicalTerminalMeasurementValidation(ValidationPass):
    """Validate Gemini physical-qubit capacity and terminal measurement.

    A physical (post-unroll) circuit may allocate at most 80 qubits and must
    contain exactly one ``qubit.stmts.Measure``, which measures each of them
    exactly once. No gate may follow that measurement.
    """

    def name(self) -> str:
        return "Physical Terminal Measurement Validation"

    def run(self, method: ir.Method) -> tuple[Any, list[ir.ValidationError]]:
        addr_analysis = address.AddressAnalysis(dialects=method.dialects)
        address_frame, _ = addr_analysis.run(method)
        total_qubits = addr_analysis.qubit_count

        analysis = _PhysicalTerminalMeasurementAnalysis(
            method.dialects,
            address_frame=address_frame,
            total_qubits=total_qubits,
        )
        frame, _ = analysis.run(method)

        errors = list(analysis.get_validation_errors())

        if total_qubits > MAX_PHYSICAL_QUBITS:
            errors.append(
                ir.ValidationError(
                    method.code,
                    f"Physical circuit allocates {total_qubits} qubits, exceeding "
                    f"the maximum of {MAX_PHYSICAL_QUBITS}.",
                )
            )

        if analysis.measure_count == 0:
            return_stmt = method.callable_region.blocks[0].last_stmt
            if return_stmt is None:
                raise RuntimeError(
                    "PhysicalTerminalMeasurementValidation: method has no statements; "
                    "cannot attach missing-measure error."
                )
            errors.append(
                ir.ValidationError(
                    return_stmt,
                    "Physical circuit must end with exactly one terminal measure "
                    "consuming all allocated qubits; none found.",
                )
            )

        return frame, errors


@qubit.dialect.register(key="lanes.validate.physical.terminal_measure")
class _PhysicalMeasureValidation(_interp.MethodTable):
    @_interp.impl(qubit.stmts.Measure)
    def measure(
        self,
        interp: _PhysicalTerminalMeasurementAnalysis,
        frame: ForwardFrame,
        stmt: qubit.stmts.Measure,
    ):
        if interp.measure_count > 0:
            interp.add_validation_error(
                stmt,
                ir.ValidationError(
                    stmt,
                    "Multiple terminal measurements are not allowed in physical circuits; "
                    "only one qubit.stmts.Measure is permitted.",
                ),
            )
        else:
            counts = Counter(_collect_qubit_ids(interp.address_frame.get(stmt.qubits)))
            repeated = sorted(qid for qid, n in counts.items() if n > 1)
            missing = sorted(set(range(interp.total_qubits)) - counts.keys())
            if repeated:
                interp.add_validation_error(
                    stmt,
                    ir.ValidationError(
                        stmt,
                        f"Terminal measure lists qubit(s) {_format_ids(repeated)} "
                        "more than once; each allocated qubit must be measured "
                        "exactly once.",
                    ),
                )
            if missing:
                interp.add_validation_error(
                    stmt,
                    ir.ValidationError(
                        stmt,
                        f"Terminal measure does not measure qubit(s) "
                        f"{_format_ids(missing)} of the {interp.total_qubits} "
                        "allocated; all qubits must be measured.",
                    ),
                )

        interp.measure_count += 1
        return (interp.lattice.bottom(),)


# NOTE: every statement of both gate dialects must be listed in the two tables
# below; a gate missing from a list falls through to `eval_fallback` and is
# silently accepted after the terminal measurement. The test suite checks each
# list against its dialect's `stmts`.


@native_gate.dialect.register(key="lanes.validate.physical.terminal_measure")
class _PhysicalNativeGateAfterMeasureValidation(_interp.MethodTable):
    @_interp.impl(native_gate.stmts.CZ)
    @_interp.impl(native_gate.stmts.R)
    @_interp.impl(native_gate.stmts.Rz)
    def gate_after_measure(
        self,
        interp: _PhysicalTerminalMeasurementAnalysis,
        frame: ForwardFrame,
        stmt: ir.Statement,
    ):
        interp.check_gate_after_measure(stmt)
        return ()


@squin_gate.dialect.register(key="lanes.validate.physical.terminal_measure")
class _PhysicalSquinGateAfterMeasureValidation(_interp.MethodTable):
    # Squin gates normally become native gates in `SquinToNative`, but one in a
    # callee that pass does not reach -- a kernel passed as a value, or mapped
    # with `ilist.map` -- stays squin until `AggressiveUnroll` inlines it.
    @_interp.impl(squin_gate.stmts.X)
    @_interp.impl(squin_gate.stmts.Y)
    @_interp.impl(squin_gate.stmts.Z)
    @_interp.impl(squin_gate.stmts.H)
    @_interp.impl(squin_gate.stmts.T)
    @_interp.impl(squin_gate.stmts.S)
    @_interp.impl(squin_gate.stmts.SqrtX)
    @_interp.impl(squin_gate.stmts.SqrtY)
    @_interp.impl(squin_gate.stmts.Rx)
    @_interp.impl(squin_gate.stmts.Ry)
    @_interp.impl(squin_gate.stmts.Rz)
    @_interp.impl(squin_gate.stmts.U3)
    @_interp.impl(squin_gate.stmts.PhasedXZ)
    @_interp.impl(squin_gate.stmts.CX)
    @_interp.impl(squin_gate.stmts.CY)
    @_interp.impl(squin_gate.stmts.CZ)
    @_interp.impl(squin_gate.stmts.CCZ)
    @_interp.impl(squin_gate.stmts.Swap)
    def gate_after_measure(
        self,
        interp: _PhysicalTerminalMeasurementAnalysis,
        frame: ForwardFrame,
        stmt: squin_gate.stmts.Gate,
    ):
        interp.check_gate_after_measure(stmt)
        return ()
