"""PhysicalPipeline runs bloqade-circuit's no-cloning validation post-unroll."""

import pytest
from bloqade.native.dialects import gate as native_gate
from kirin.dialects import ilist
from kirin.ir.exception import ValidationErrorGroup

from bloqade import squin
from bloqade.lanes.transform import PhysicalPipeline

# bloqade-circuit registers no-cloning impls for native R/Rz/CZ from
# QuEraComputing/bloqade-circuit#926 on. Before that, every gate is native by
# the time the pass runs, so it can only see the squin noise channels.
_native_gates_covered = pytest.mark.skipif(
    "validate.nocloning.flatkernel" not in native_gate.dialect.interps,
    reason="installed bloqade-circuit has no native-gate no-cloning impls "
    "(QuEraComputing/bloqade-circuit#926)",
)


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


@_native_gates_covered
def test_single_qubit_gate_with_a_repeated_qubit_is_rejected():
    """Used to fail in placement: ``Atoms can't occupy the same location``."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.x(ilist.IList([q[0], q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate R applies to the qubits {0} more than once."]


@_native_gates_covered
def test_cz_sharing_a_qubit_is_rejected():
    """Used to fail in placement: ``invalid CZ pair``."""

    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.broadcast.cz(ilist.IList([q[0]]), ilist.IList([q[0]]))
        return squin.broadcast.measure(q)

    assert _messages(kernel) == ["Gate C_Z applies to the qubits {0} more than once."]
