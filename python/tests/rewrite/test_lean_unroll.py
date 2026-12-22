"""``LeanUnroll`` against ``AggressiveUnroll``."""

from collections import Counter
from collections.abc import Callable
from typing import Any, Literal, TypeVar

import pytest
from benchmarks.kernels import select_benchmark_cases
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.squin.gate import stmts as gate
from bloqade.types import Qubit
from kirin import ir
from kirin.dialects import func, ilist
from kirin.prelude import basic_no_opt

from bloqade import squin
from bloqade.lanes.arch.gemini.logical import upstream
from bloqade.lanes.arch.gemini.physical import get_arch_spec
from bloqade.lanes.dialects import steane713
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.lanes.rewrite.lean_unroll import LeanUnroll
from bloqade.lanes.transform import (
    LogicalPipeline,
    MoveToSquinLogical,
    NativeToPlace,
    PhysicalNativeToPlace,
    move_to_squin,
    native_to_place,
)


def _assert_same_iterations(
    kernel: ir.Method, prepare: Callable[[ir.Method], object] = lambda mt: None
):
    """Both passes must do the same in every iteration, not only in the end, where a
    skipped step would show only rarely."""
    methods = kernel.similar(), kernel.similar()
    passes = AggressiveUnroll(kernel.dialects), LeanUnroll(kernel.dialects)
    for mt in methods:
        prepare(mt)

    for _ in range(32):
        expected, got = (unroll(mt) for unroll, mt in zip(passes, methods))
        assert got == expected
        assert methods[1].print_str() == methods[0].print_str()
        assert methods[1].self_type == methods[0].self_type
        assert [a.type for a in methods[1].callable_region.blocks[0].args] == [
            a.type for a in methods[0].callable_region.blocks[0].args
        ]
        if not expected.has_done_something:
            break


def _fold(mt: ir.Method):
    """So that the first ``Fold`` has nothing left to do."""
    AggressiveUnroll(mt.dialects).fold.fixpoint(mt)


@basic_no_opt
def one_if_positive(n: int):
    if n > 0:
        return 1
    return 0


@basic_no_opt
def unused_result(n: int):
    """Lowered to several blocks, unlike ``squin`` kernels. The call is dead, but that
    shows only once the second ``Fold`` has removed the block that uses it."""
    result = one_if_positive(n)
    enabled = False
    if enabled:
        return result
    return 0


@squin.kernel(fold=False)
def calls_by_index():
    """Which gate is called is known once the loop is unrolled, and calling it takes
    another ``Fold`` after that."""
    q = squin.qalloc(2)
    gates = (squin.x, squin.y)
    for i in range(2):
        gates[i](q[i])


Length = TypeVar("Length", bound=int)


@squin.kernel
def cz_if(
    controls: ilist.IList[Qubit, Length],
    targets: ilist.IList[Qubit, Length],
    enabled: bool,
):
    if enabled:
        gate.CZ(controls, targets)  # type: ignore[arg-type]


@squin.kernel(fold=False)
def twice_as_many(q: ilist.IList[Qubit, Any], three: ilist.IList[Qubit, Literal[3]]):
    """The length of ``both`` takes two rounds of type inference: that of ``q`` is
    known only from the CZ that comes after."""
    both = q + q
    cz_if(q, three, True)
    return both


@squin.kernel(fold=False)
def length_of_two(q: ilist.IList[Qubit, Literal[2]]):
    """The first ``TypeInfer`` changes the return type and nothing else."""
    return len(q)


@pytest.mark.parametrize("prepare", [lambda mt: None, _fold], ids=["fresh", "folded"])
@pytest.mark.parametrize(
    "kernel",
    [unused_result, calls_by_index, twice_as_many, length_of_two]
    + [case.kernel for case in select_benchmark_cases({"small"})],
    ids=lambda kernel: kernel.sym_name,
)
def test_every_iteration_is_the_same(kernel: ir.Method, prepare):
    _assert_same_iterations(kernel, prepare)


@basic_no_opt
def one_call(n: int):
    one_if_positive(n)
    return n


def test_a_fold_that_gives_up_is_repeated():
    """``Fold`` stops after 32 rounds, and then does not report that it did anything."""

    def prepare(mt: ir.Method):
        # Each call only feeds the next, so they are removed one per round.
        end = mt.callable_region.blocks[0].last_stmt
        assert end is not None
        value: ir.SSAValue = mt.args[0]
        for _ in range(110):
            call = func.Invoke((value,), callee=one_if_positive)
            call.insert_before(end)
            value = call.result
        AggressiveUnroll(mt.dialects).fold.unsafe_run(mt)

    _assert_same_iterations(one_call, prepare)


@squin.kernel
def x_on_two():
    q = squin.qalloc(2)
    squin.broadcast.x(q)


@basic_no_opt
def closure_with_branches(n: int):
    def inner(m: int):
        if m > n:
            return 1
        return 0

    return inner


@pytest.mark.parametrize(
    "kernel, inferred, folds, typeinfers",
    [
        (x_on_two, True, 1, 1),
        # It may call itself, and what a call to it returns depends on this.
        (x_on_two, False, 1, 2),
        # `Fold` simplifies the CFG of closures as well.
        (closure_with_branches, True, 2, 1),
    ],
)
def test_what_runs_again_when_there_is_nothing_left_to_do(
    kernel: ir.Method, inferred: bool, folds: int, typeinfers: int
):
    mt = kernel.similar()
    unroll = LeanUnroll(mt.dialects)
    unroll.fixpoint(mt)
    mt.inferred = inferred

    runs: Counter[str] = Counter()

    def count(pass_: Any, name: str):
        original = pass_.unsafe_run

        def unsafe_run(mt: ir.Method):
            runs[name] += 1
            return original(mt)

        pass_.unsafe_run = unsafe_run

    count(unroll.fold, "fold")
    count(unroll.scf_unroll.fold, "fold")
    count(unroll.scf_unroll.typeinfer, "typeinfer")
    count(unroll.typeinfer, "typeinfer")

    assert not unroll.unsafe_run(mt).has_done_something
    assert runs == {"fold": folds, "typeinfer": typeinfers}


def _compiled_both_ways(monkeypatch: pytest.MonkeyPatch, compile_) -> tuple[str, str]:
    """What ``compile_`` returns with each pass at the library's call sites."""
    outputs = []
    for pass_cls in (AggressiveUnroll, LeanUnroll):
        for module in (native_to_place, move_to_squin, upstream):
            monkeypatch.setattr(module, "LeanUnroll", pass_cls)
        outputs.append(compile_().print_str())
    return outputs[0], outputs[1]


@pytest.mark.parametrize("stage", [NativeToPlace, PhysicalNativeToPlace])
@pytest.mark.parametrize(
    "case", select_benchmark_cases({"small", "medium"}), ids=lambda case: case.case_id
)
def test_native_to_place_output_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, stage, case
):
    expected, got = _compiled_both_ways(
        monkeypatch, lambda: stage(arch_spec=get_arch_spec()).emit(case.kernel)
    )
    assert got == expected


@squin.kernel.add(steane713)
def logical_ghz():
    q = squin.qalloc(3)
    squin.h(q[0])
    squin.cx(q[0], q[1])
    squin.cx(q[1], q[2])
    return steane713.terminal_measure(q)


def test_noisy_logical_kernel_is_unchanged(monkeypatch: pytest.MonkeyPatch):
    """All three call sites: ``native_to_place``, then ``upstream`` for the noisy
    initialization, then ``move_to_squin``."""

    # Gemini's decorators hand the pipeline a kernel that is flat already.
    kernel = logical_ghz.similar()
    AggressiveUnroll(kernel.dialects).fixpoint(kernel)

    def compile_() -> ir.Method:
        noise_model = generate_logical_noise_model()
        move = LogicalPipeline(transversal_rewrite=True).emit(kernel, no_raise=False)
        return MoveToSquinLogical(
            arch_spec=get_arch_spec(),
            noise_model=noise_model,
            add_noise=True,
            aggressive_unroll=True,
        ).emit(move, no_raise=False)

    expected, got = _compiled_both_ways(monkeypatch, compile_)
    assert "single_qubit_pauli_channel" in expected
    assert got == expected
