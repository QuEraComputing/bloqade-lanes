"""Temporary kernel decorator for the logical benchmark variants.

The logical pipeline accepts exactly one measurement: the Gemini logical
``terminal_measure`` (``steane713``), which ``@squin.kernel`` cannot express,
while the physical pipeline accepts only squin's own ``measure``. So a case
that runs in both suites carries two kernels: the ``@squin.kernel`` one for
the physical suite and a ``@logical_kernel`` one for the logical suite.

``logical_kernel`` is squin's dialect group plus ``steane713``. Like
``@logical.kernel`` it stamps every terminal measurement with Steane
[[7,1,3]]'s seven physical qubits, and it unrolls the kernel when it is
decorated: the logical pipeline's measurement-ID validation cannot see through
a register built in a loop, as GHZ's is. It stands in for ``@logical.kernel``,
which lanes does not depend on; replace it with that decorator once it is
available here.
"""

from bloqade.decoders.dialects import annotate
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.squin import gate, noise
from kirin import ir, rewrite
from kirin.dialects import debug
from kirin.prelude import structural_no_opt

from bloqade import qubit
from bloqade.lanes.dialects import steane713
from bloqade.lanes.rewrite.qubit_count import InsertQubitCount

__all__ = ["logical_kernel"]


@ir.dialect_group(
    structural_no_opt.union([qubit, noise, gate, debug, annotate, steane713])
)
def logical_kernel(self):
    unroll = AggressiveUnroll(self)

    def run_pass(method: ir.Method) -> None:
        method.verify()
        # Before the unroll's type inference, which reads the width to type
        # the measurement result.
        rewrite.Walk(InsertQubitCount(7)).rewrite(method.code)
        unroll.fixpoint(method)

    return run_pass
