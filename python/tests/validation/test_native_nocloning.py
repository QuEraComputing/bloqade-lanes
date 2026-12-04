"""Tests for NativeNoCloningValidation and its wiring into PhysicalPipeline."""

from typing import Any

import pytest
from bloqade.native.upstream.squin2native import SquinToNative
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.types import Qubit
from kirin.dialects import ilist
from kirin.ir.exception import ValidationErrorGroup

from bloqade import squin
from bloqade.lanes.transform import PhysicalPipeline
from bloqade.lanes.validation.native_nocloning import NativeNoCloningValidation


def _messages(kernel) -> list[str]:
    """Lower to the flat native IR, as the physical pipeline does, and validate."""
    out = SquinToNative().emit(kernel, no_raise=False)
    AggressiveUnroll(out.dialects, no_raise=False).fixpoint(out)
    _, errors = NativeNoCloningValidation().run(out)
    return sorted(str(e.args[0]) for e in errors)


def test_distinct_qubits_are_valid():
    @squin.kernel
    def kernel():
        q = squin.qalloc(3)
        squin.broadcast.x(ilist.IList([q[0], q[1]]))
        squin.broadcast.rz(0.25, ilist.IList([q[1], q[2]]))
        squin.broadcast.cz(ilist.IList([q[0]]), ilist.IList([q[1]]))
        # The same qubit in two *separate* gates is fine.
        squin.x(q[0])
        return squin.broadcast.measure(q)

    assert _messages(kernel) == []


def test_single_qubit_gate_with_a_repeated_qubit():
    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate R applies to the qubits {0} more than once."]


def test_rz_with_a_repeated_qubit():
    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.rz(0.25, ilist.IList([q[1], q[1]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate RZ applies to the qubits {1} more than once."]


def test_cz_sharing_a_qubit_between_control_and_target():
    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.cz(ilist.IList([q[0]]), ilist.IList([q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate C_Z applies to the qubits {0} more than once."]


def test_cz_repeating_a_control():
    @squin.kernel
    def kernel():
        q = squin.qalloc(4)
        squin.broadcast.cz(ilist.IList([q[0], q[0]]), ilist.IList([q[1], q[2]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate C_Z applies to the qubits {0} more than once."]


def test_every_violation_is_reported():
    @squin.kernel
    def kernel():
        q = squin.qalloc(3)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        squin.broadcast.cz(ilist.IList([q[1]]), ilist.IList([q[1]]))
        squin.broadcast.rz(0.25, ilist.IList([q[2], q[2]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == [
        "Gate C_Z applies to the qubits {1} more than once.",
        "Gate R applies to the qubits {0} more than once.",
        "Gate RZ applies to the qubits {2} more than once.",
    ]


def test_unresolved_registers_are_skipped():
    """A register AddressAnalysis cannot resolve is not judged, as upstream.

    Here both CZ operands are the same argument, so it is a real violation --
    one this analysis cannot see without knowing which qubits ``qs`` holds.
    """

    @squin.kernel
    def kernel(qs: ilist.IList[Qubit, Any]):
        squin.broadcast.x(qs)
        squin.broadcast.cz(qs, qs)

    assert _messages(kernel) == []


def test_upstream_squin_impls_still_apply():
    """The lanes key is consulted first; squin gates fall through to upstream.

    Unrolled without ``SquinToNative``, so the gate stays a ``squin.gate.X``.
    """

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        return squin.broadcast.measure(q)

    out = kernel.similar()
    AggressiveUnroll(out.dialects, no_raise=False).fixpoint(out)
    _, errors = NativeNoCloningValidation().run(out)

    assert [str(e.args[0]) for e in errors] == [
        "Gate X applies to the qubits {0} more than once."
    ]


# ---------------------------------------------------------------------------
# PhysicalPipeline wiring
# ---------------------------------------------------------------------------


def _pipeline_messages(kernel) -> list[str]:
    with pytest.raises(ValidationErrorGroup) as exc_info:
        PhysicalPipeline().emit(kernel, no_raise=False)
    return sorted(str(e.args[0]) for e in exc_info.value.errors)


def test_pipeline_rejects_a_single_qubit_gate_with_a_repeated_qubit():
    """Used to fail in placement: ``Atoms can't occupy the same location``."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        return squin.broadcast.measure(q)

    assert _pipeline_messages(kernel) == [
        "Gate R applies to the qubits {0} more than once."
    ]


def test_pipeline_rejects_a_cz_sharing_a_qubit():
    """Used to fail in placement: ``invalid CZ pair``."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.cz(ilist.IList([q[0]]), ilist.IList([q[0]]))
        return squin.broadcast.measure(q)

    assert _pipeline_messages(kernel) == [
        "Gate C_Z applies to the qubits {0} more than once."
    ]


def test_pipeline_reports_no_cloning_with_terminal_measure_errors():
    """One suite: a no-cloning error does not hide a terminal-measure error."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        squin.qubit.measure(q[0])  # leaves q[1] unmeasured

    with pytest.raises(ValidationErrorGroup) as exc_info:
        PhysicalPipeline().emit(kernel, no_raise=False)

    messages = [str(e.args[0]) for e in exc_info.value.errors]
    assert "Gate R applies to the qubits {0} more than once." in messages
    assert len(messages) >= 2
