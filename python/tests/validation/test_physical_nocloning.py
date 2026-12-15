"""PhysicalPipeline runs bloqade-circuit's no-cloning validation post-unroll."""

import pytest
from bloqade.native.dialects import gate as native_gate
from kirin.dialects import ilist
from kirin.ir.exception import ValidationErrorGroup

from bloqade import squin
from bloqade.lanes.transform import PhysicalPipeline


def _messages(kernel) -> list[str]:
    with pytest.raises(ValidationErrorGroup) as exc_info:
        PhysicalPipeline().emit(kernel, no_raise=False)
    return sorted(str(e.args[0]) for e in exc_info.value.errors)


def test_well_formed_kernel_compiles():
    @squin.kernel
    def kernel():
        q = squin.qalloc(3)
        squin.broadcast.x(ilist.IList([q[0], q[1]]))
        squin.broadcast.depolarize(0.01, ilist.IList([q[1], q[2]]))
        squin.broadcast.cz(ilist.IList([q[0]]), ilist.IList([q[1]]))
        return squin.broadcast.measure(q)

    PhysicalPipeline().emit(kernel, no_raise=False)


def test_noise_channel_with_a_repeated_qubit_is_rejected():
    """Noise channels stay squin statements, so upstream's impls already apply."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.depolarize(0.01, ilist.IList([q[0], q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == [
        "Gate DEPOLARIZE applies to the qubits {0} more than once."
    ]


def test_no_cloning_and_terminal_measure_errors_are_reported_together():
    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.depolarize(0.01, ilist.IList([q[0], q[0]]))
        squin.qubit.measure(q[0])  # leaves q[1] unmeasured

    messages = _messages(kernel)
    assert "Gate DEPOLARIZE applies to the qubits {0} more than once." in messages
    assert len(messages) >= 2


def test_native_gate_nocloning_impls_registered():
    """The pass sees native gates only through these impls.

    bloqade-circuit registers them from QuEraComputing/bloqade-circuit#926 (0.16)
    on, and every gate is native by the time the pass runs. Without the impls,
    the pass sees only the squin noise channels, and the two tests below fail.
    Asserting the key directly reports that root cause instead.
    """
    assert "validate.nocloning.flatkernel" in native_gate.dialect.interps


def test_single_qubit_gate_with_a_repeated_qubit_is_rejected():
    """Used to fail in placement: ``Atoms can't occupy the same location``."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate R applies to the qubits {0} more than once."]


def test_cz_sharing_a_qubit_is_rejected():
    """Used to fail in placement: ``invalid CZ pair``."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.cz(ilist.IList([q[0]]), ilist.IList([q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate C_Z applies to the qubits {0} more than once."]
