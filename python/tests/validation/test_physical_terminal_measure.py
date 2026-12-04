"""Tests for PhysicalTerminalMeasurementValidation."""

import bloqade.qubit as qubit
import bloqade.squin as squin
import pytest
from bloqade.native.dialects import gate as native_gate
from bloqade.native.upstream.squin2native import SquinToNative
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.squin import gate as squin_gate
from bloqade.types import Qubit
from kirin.dialects import ilist
from kirin.ir.exception import ValidationErrorGroup

from bloqade.lanes.transform import PhysicalPipeline
from bloqade.lanes.validation.terminal_measure import (
    PhysicalTerminalMeasurementValidation,
    _PhysicalTerminalMeasurementAnalysis,
)


def _unroll(kernel):
    """Run SquinToNative + AggressiveUnroll — the IR the pipeline validates."""
    out = SquinToNative().emit(kernel)
    AggressiveUnroll(out.dialects, no_raise=True).fixpoint(out)
    return out


def _validate(kernel):
    """Unroll as the pipeline does, then validate."""
    _, errors = PhysicalTerminalMeasurementValidation().run(_unroll(kernel))
    return errors


def test_valid_kernel_passes():
    """Single measure consuming all qubits — no errors."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        squin.qubit.measure(ilist.IList([reg[0], reg[1]]))  # type: ignore[arg-type]

    assert _validate(kernel) == []


def test_missing_measure_raises():
    """No measure statement — validation error about missing terminal measure."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)  # noqa: F841

    errors = _validate(kernel)
    assert len(errors) >= 1
    assert any(
        "terminal" in str(e).lower() or "measure" in str(e).lower() for e in errors
    )


def test_partial_measure_raises():
    """Measure covers only 1 of 2 allocated qubits — validation error."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        squin.qubit.measure(ilist.IList([reg[0]]))  # type: ignore[arg-type]

    errors = _validate(kernel)
    assert len(errors) >= 1
    assert any("2" in str(e) or "allocated" in str(e).lower() for e in errors)


def test_multiple_measures_raises():
    """Two measure statements — validation error."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        squin.qubit.measure(ilist.IList([reg[0]]))  # type: ignore[arg-type]
        squin.qubit.measure(ilist.IList([reg[1]]))  # type: ignore[arg-type]

    errors = _validate(kernel)
    assert len(errors) >= 1
    assert any(
        "multiple" in str(e).lower() or "more than one" in str(e).lower()
        for e in errors
    )


def test_repeated_qubit_is_reported():
    """A qubit listed twice is reported, even though every qubit is covered.

    Comparing *sets* of qubit IDs collapses the repeat, so this used to pass
    validation and fail later in placement with an ``AssertionError``.
    """

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        return squin.broadcast.measure(ilist.IList([reg[0], reg[1], reg[0]]))

    errors = _validate(kernel)
    assert len(errors) == 1, errors
    assert "more than once" in str(errors[0])
    assert "qubit(s) 0" in str(errors[0])


def test_repeated_and_missing_qubits_are_both_reported():
    """``[q0, q0]`` on two qubits has the right length but the wrong qubits."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        return squin.broadcast.measure(ilist.IList([reg[0], reg[0]]))

    messages = [str(e) for e in _validate(kernel)]
    assert len(messages) == 2, messages
    assert any("more than once" in m and "qubit(s) 0" in m for m in messages)
    assert any("does not measure" in m and "qubit(s) 1" in m for m in messages)


def test_pipeline_reports_repeated_qubit_instead_of_crashing():
    """The validation error surfaces from the pipeline, before placement."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        return squin.broadcast.measure(ilist.IList([reg[0], reg[1], reg[0]]))

    with pytest.raises(ValidationErrorGroup, match="more than once"):
        PhysicalPipeline().emit(kernel, no_raise=False)


def test_every_gate_after_measure_is_reported():
    """Each native gate after the terminal measure gets its own error."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(2)
        squin.h(reg[0])
        m = squin.broadcast.measure(reg)
        squin.x(reg[0])
        squin.rz(0.25, reg[1])
        squin.cz(reg[0], reg[1])
        return m

    out = _unroll(kernel)

    # Guard the premise: every native gate statement appears after the measure.
    stmts = list(out.callable_region.walk())
    measure_at = next(
        i for i, s in enumerate(stmts) if isinstance(s, qubit.stmts.Measure)
    )
    gates_after = [s for s in stmts[measure_at:] if s.dialect is native_gate.dialect]
    assert {type(s) for s in gates_after} == set(native_gate.dialect.stmts)

    _, errors = PhysicalTerminalMeasurementValidation().run(out)
    assert len(errors) == len(gates_after), errors
    assert all("after the terminal measurement" in str(e) for e in errors)


@squin.kernel
def _flip(q: Qubit):
    squin.x(q)


@squin.kernel
def _apply(f, q: Qubit):
    f(q)


@squin.kernel
def _gate_through_kernel_argument():
    reg = squin.qalloc(1)
    m = squin.broadcast.measure(reg)
    _apply(_flip, reg[0])
    return m


@squin.kernel
def _gate_through_map():
    reg = squin.qalloc(2)
    m = squin.broadcast.measure(reg)
    ilist.map(_flip, reg)
    return m


@pytest.mark.parametrize(
    "kernel", [_gate_through_kernel_argument, _gate_through_map], ids=["arg", "map"]
)
def test_squin_gate_after_measure_is_reported(kernel):
    """A squin gate that reaches the flat IR after the measure is reported.

    ``SquinToNative`` only rewrites callees it reaches through static calls, so
    a gate inside a kernel passed as a value, or mapped with ``ilist.map``,
    stays a squin gate until ``AggressiveUnroll`` inlines it.
    """
    out = _unroll(kernel)

    # Guard the premise: the gate survives as a squin statement after the measure.
    stmts = list(out.callable_region.walk())
    measure_at = next(
        i for i, s in enumerate(stmts) if isinstance(s, qubit.stmts.Measure)
    )
    gates_after = [s for s in stmts[measure_at:] if s.dialect is squin_gate.dialect]
    assert gates_after, "expected a squin gate after the measure"

    _, errors = PhysicalTerminalMeasurementValidation().run(out)
    assert len(errors) == len(gates_after), errors
    assert all("Gate x is applied after" in str(e) for e in errors)


@pytest.mark.parametrize(
    "dialect", [native_gate.dialect, squin_gate.dialect], ids=["native", "squin"]
)
def test_every_gate_statement_is_checked_after_measure(dialect):
    """A gate missing from the impl tables would pass after the measure."""

    @squin.kernel
    def kernel():
        reg = squin.qalloc(1)
        return squin.broadcast.measure(reg)

    group = _unroll(kernel).dialects
    assert dialect in group, f"{dialect.name} is not in the post-unroll group"
    registry = group.registry.interpreter(
        keys=_PhysicalTerminalMeasurementAnalysis.keys
    )
    covered = {sig.head for sig in registry}
    missing = {stmt.__name__ for stmt in dialect.stmts if stmt not in covered}
    assert (
        not missing
    ), f"{dialect.name} gates without a post-measurement check: {missing}"
