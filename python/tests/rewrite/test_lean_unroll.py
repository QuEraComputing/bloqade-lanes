"""``LeanUnroll`` against ``AggressiveUnroll``."""

import re
from collections import Counter
from collections.abc import Callable
from typing import Any, Literal, TypeVar

import pytest
from benchmarks.kernels import select_benchmark_cases
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.squin.gate import stmts as gate
from bloqade.types import Qubit
from kirin import ir
from kirin.dialects import func, ilist, scf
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


def _iterations(
    pass_cls: type[AggressiveUnroll],
    kernel: ir.Method,
    prepare: Callable[[ir.Method], object],
) -> list[tuple[object, ...]]:
    """What each iteration returns and leaves behind."""
    mt = kernel.similar()
    prepare(mt)
    unroll = pass_cls(mt.dialects)
    original = unroll.unsafe_run
    iterations: list[tuple[object, ...]] = []

    def unsafe_run(mt: ir.Method):
        result = original(mt)
        arg_types = [arg.type for arg in mt.callable_region.blocks[0].args]
        iterations.append((result, mt.print_str(), mt.self_type, arg_types))
        return result

    unroll.unsafe_run = unsafe_run
    unroll.fixpoint(mt)
    return iterations


def _assert_same_iterations(
    kernel: ir.Method, prepare: Callable[[ir.Method], object] = lambda mt: None
):
    """Both passes must do the same in every iteration, not only in the end, where a
    skipped step would show only rarely."""
    expected = _iterations(AggressiveUnroll, kernel, prepare)
    assert _iterations(LeanUnroll, kernel, prepare) == expected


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


def _count_runs(unroll: LeanUnroll) -> Counter[str]:
    """Updated whenever ``unroll`` folds or infers types."""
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
    return runs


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

    runs = _count_runs(unroll)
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


# --- Loops over a list. Each kernel has a twin that loops over the indices instead.


def _unrolled(pass_cls: type[AggressiveUnroll], kernel: ir.Method) -> ir.Method:
    mt = kernel.similar()
    pass_cls(mt.dialects).fixpoint(mt)
    return mt


def _count(mt: ir.Method, stmt_type: type[ir.Statement]) -> int:
    return sum(isinstance(stmt, stmt_type) for stmt in mt.callable_region.walk())


def _without_names(mt: ir.Method) -> str:
    names: dict[str, str] = {}
    text = re.sub(
        r"%[\w.]+",
        lambda match: names.setdefault(match.group(), f"%{len(names)}"),
        mt.print_str().replace(f"@{mt.sym_name}", "").partition("} // func.func")[0],
    )
    return re.sub(r"[ \t]+", " ", text)


@squin.kernel
def argument(q: ilist.IList[Qubit, Literal[3]]):
    for qubit in q:
        squin.x(qubit)


@squin.kernel
def argument_by_index(q: ilist.IList[Qubit, Literal[3]]):
    for i in range(len(q)):
        squin.x(q[i])


@squin.kernel(fold=False, typeinfer=False)
def renamed(q: ilist.IList[Qubit, Literal[3]]):
    """At first the new names have no type, so the loop is not known to be over a
    list."""
    data = q
    also_data = data
    for qubit in also_data:
        squin.x(qubit)


@squin.kernel(fold=False, typeinfer=False)
def renamed_by_index(q: ilist.IList[Qubit, Literal[3]]):
    data = q
    also_data = data
    for i in range(len(also_data)):
        squin.x(also_data[i])


@squin.kernel
def x_on_each(q: ilist.IList[Qubit, Any]):
    for qubit in q:
        squin.x(qubit)


@squin.kernel
def x_on_each_by_index(q: ilist.IList[Qubit, Any]):
    for i in range(len(q)):
        squin.x(q[i])


@squin.kernel
def in_helper():
    x_on_each(squin.qalloc(3))


@squin.kernel
def in_helper_by_index():
    x_on_each_by_index(squin.qalloc(3))


@squin.kernel
def nested():
    controls = squin.qalloc(2)
    targets = squin.qalloc(3)
    for control in controls:
        squin.h(control)
        for target in targets:
            squin.cx(control, target)


@squin.kernel
def nested_by_index():
    controls = squin.qalloc(2)
    targets = squin.qalloc(3)
    for i in range(len(controls)):
        squin.h(controls[i])
        for j in range(len(targets)):
            squin.cx(controls[i], targets[j])


@squin.kernel
def carried():
    q = squin.qalloc(3)
    angle = 0.1
    for qubit in q:
        squin.rx(angle, qubit)
        angle = angle + 0.1
    squin.rz(angle, q[0])


@squin.kernel
def carried_by_index():
    q = squin.qalloc(3)
    angle = 0.1
    for i in range(len(q)):
        squin.rx(angle, q[i])
        angle = angle + 0.1
    squin.rz(angle, q[0])


@squin.kernel
def in_closure():
    q = squin.qalloc(3)

    def x_on_each_of(r: ilist.IList[Qubit, Any]):
        for qubit in r:
            squin.x(qubit)

    x_on_each_of(q)


@squin.kernel
def in_closure_by_index():
    q = squin.qalloc(3)

    def x_on_each_of(r: ilist.IList[Qubit, Any]):
        for i in range(len(r)):
            squin.x(r[i])

    x_on_each_of(q)


@squin.kernel
def no_qubits(q: ilist.IList[Qubit, Literal[0]]):
    for qubit in q:
        squin.x(qubit)


@squin.kernel
def no_qubits_by_index(q: ilist.IList[Qubit, Literal[0]]):
    for i in range(len(q)):
        squin.x(q[i])


@basic_no_opt
def at_most_three(n: int):
    if n > 3:
        return 3
    return n


@squin.kernel
def after_branch(n: int):
    """The call is inlined as several blocks, and the loop is not in the first."""
    q = squin.qalloc(3)
    n = at_most_three(n)
    for qubit in q:
        squin.x(qubit)
    return n


@squin.kernel
def after_branch_by_index(n: int):
    q = squin.qalloc(3)
    n = at_most_three(n)
    for i in range(len(q)):
        squin.x(q[i])
    return n


@squin.kernel
def carried_list(q: ilist.IList[Qubit, Any], both: bool):
    """Raises if the loop is unrolled at the end of an iteration."""
    last = q
    count = 0
    for qubit in squin.qalloc(3):
        count = count + len(last + [qubit])
        if both:
            last = [qubit, qubit]
        else:
            last = [qubit]
    return count


@squin.kernel
def carried_list_by_index(q: ilist.IList[Qubit, Any], both: bool):
    last = q
    count = 0
    qubits = squin.qalloc(3)
    for i in range(len(qubits)):
        qubit = qubits[i]
        count = count + len(last + [qubit])
        if both:
            last = [qubit, qubit]
        else:
            last = [qubit]
    return count


@squin.kernel
def collected(q: ilist.IList[Qubit, Literal[4]]):
    """``[]`` is a constant, unlike the lists that are added to it."""
    data = []
    for i in range(2):
        data = data + q[2 * i : 2 * i + 2]
    for qubit in data:
        squin.h(qubit)


@squin.kernel
def collected_by_index(q: ilist.IList[Qubit, Literal[4]]):
    data = []
    for i in range(2):
        data = data + q[2 * i : 2 * i + 2]
    for i in range(len(data)):
        squin.h(data[i])


@squin.kernel
def layers(q: ilist.IList[Qubit, Literal[3]]):
    """More loops than ``fixpoint`` has rounds. The registers go through each of them,
    so the lists are not known until the loop before is unrolled."""
    ancillas = squin.qalloc(2)
    for _ in range(40):
        for qubit in ancillas[1:]:
            squin.cx(ancillas[0], qubit)
        for qubit in q + ancillas:
            squin.cx(q[0], qubit)


@squin.kernel
def layers_by_index(q: ilist.IList[Qubit, Literal[3]]):
    ancillas = squin.qalloc(2)
    for _ in range(40):
        rest = ancillas[1:]
        for i in range(len(rest)):
            qubit = rest[i]
            squin.cx(ancillas[0], qubit)
        every = q + ancillas
        for i in range(len(every)):
            qubit = every[i]
            squin.cx(q[0], qubit)


@pytest.mark.parametrize(
    "kernel, by_index",
    [
        (argument, argument_by_index),
        (renamed, renamed_by_index),
        (in_helper, in_helper_by_index),
        (nested, nested_by_index),
        (carried, carried_by_index),
        (in_closure, in_closure_by_index),
        (no_qubits, no_qubits_by_index),
        (after_branch, after_branch_by_index),
        (carried_list, carried_list_by_index),
        (collected, collected_by_index),
        (layers, layers_by_index),
    ],
    ids=lambda kernel: kernel.sym_name,
)
def test_a_loop_over_a_list_unrolls_like_one_over_its_indices(
    kernel: ir.Method, by_index: ir.Method
):
    assert _count(_unrolled(AggressiveUnroll, kernel), scf.For) > 0
    got = _unrolled(LeanUnroll, kernel)
    assert _count(got, scf.For) == 0
    assert _without_names(got) == _without_names(_unrolled(AggressiveUnroll, by_index))


def test_a_loop_over_a_list_is_unrolled_at_once():
    """And ``Fold`` runs again after it, though it had nothing to do before."""
    mt = _unrolled(AggressiveUnroll, argument)
    unroll = LeanUnroll(mt.dialects)
    runs = _count_runs(unroll)
    unroll.fixpoint(mt, max_iter=1)
    assert _count(mt, scf.For) == 0
    assert runs["fold"] == 2


def test_one_pass_for_several_kernels():
    unroll = LeanUnroll(argument.dialects)
    for kernel in (argument, no_qubits, argument):
        mt = kernel.similar()
        unroll.fixpoint(mt)
        assert _count(mt, scf.For) == 0


@squin.kernel
def body_with_branches(n: int):
    """``at_most_three`` is inlined into the inner loop as several blocks, before the
    outer loop is unrolled."""
    q = squin.qalloc(2)
    count = 0
    for _ in range(len(q)):
        for _ in q:
            count = count + at_most_three(n)
    return count


def test_a_loop_body_with_branches_is_not_cut_off():
    for pass_cls in (AggressiveUnroll, LeanUnroll):
        with pytest.raises(ir.ValidationError, match="must have a single block"):
            _unrolled(pass_cls, body_with_branches)


@squin.kernel
def in_branch(enabled: bool):
    q = squin.qalloc(3)
    if enabled:
        for qubit in q:
            squin.x(qubit)


@squin.kernel
def after_unresolved_branch(enabled: bool):
    """The branch returns ``q``, though it does not change it."""
    q = squin.qalloc(3)
    if enabled:
        for i in range(3):
            squin.x(q[i])
    for qubit in q:
        squin.h(qubit)


@squin.kernel
def in_loop(n: int):
    q = squin.qalloc(3)
    for _ in range(n):
        for qubit in q:
            squin.x(qubit)


@squin.kernel
def in_returned_closure(angle: float):
    def rx_on_three(q: ilist.IList[Qubit, Literal[3]]):
        for qubit in q:
            squin.rx(angle, qubit)

    return rx_on_three


@squin.kernel
def invalid_slice(q: ilist.IList[Qubit, Literal[3]]):
    for qubit in q[::0]:
        squin.x(qubit)


@squin.kernel
def over_results():
    for result in squin.broadcast.measure(squin.qalloc(3)):
        squin.set_detector([result], [0.0])


# The rest are over a list whose inferred type states a length that it need not have.


@squin.kernel
def narrowed_argument(q: ilist.IList[Qubit, Any], enabled: bool):
    """``CZ`` needs as many qubits in ``q``, but there may be no ``CZ``."""
    if enabled:
        squin.broadcast.cz(q, squin.qalloc(3))  # type: ignore[arg-type]
    for qubit in q:
        squin.x(qubit)


@squin.kernel
def narrowed_result(fewer: bool, enabled: bool):
    q = squin.qalloc(3)
    if fewer:
        q = squin.qalloc(2)
    if enabled:
        squin.broadcast.cz(q, squin.qalloc(3))  # type: ignore[arg-type]
    for qubit in q:
        squin.x(qubit)


@squin.kernel
def sum_of_lists(a: Qubit, b: Qubit, both: bool):
    """The type of the sum states the length of ``[b]``."""
    q = [a]
    if both:
        q = [a, a]
    for qubit in q + [b]:
        squin.x(qubit)


@squin.kernel
def x_on_each_later(q: ilist.IList[Qubit, Any]):
    x_on_each(q)


@squin.kernel
def x_on_each_much_later(q: ilist.IList[Qubit, Any]):
    x_on_each_later(q)


@squin.kernel
def two_and_three(enabled: bool):
    """The ``CZ`` does not fit ``b``, which gets the type ``Bottom`` before the loop
    is inlined."""
    a = squin.qalloc(2)
    b = squin.qalloc(3)
    if enabled:
        squin.broadcast.cz(a, b)
    x_on_each_much_later(b)


@pytest.mark.parametrize(
    "kernel",
    [
        x_on_each,
        in_branch,
        after_unresolved_branch,
        in_loop,
        in_returned_closure,
        invalid_slice,
        over_results,
    ]
    + [narrowed_argument, narrowed_result, sum_of_lists, two_and_three],
    ids=lambda kernel: kernel.sym_name,
)
def test_a_loop_that_cannot_be_unrolled_is_left_alone(kernel: ir.Method):
    assert _count(_unrolled(AggressiveUnroll, kernel), scf.For) > 0
    _assert_same_iterations(kernel)


@squin.kernel
def length_of_new(n: int):
    return len(squin.qalloc(n))


@squin.kernel
def two_not_three():
    n = length_of_new(2)
    q = squin.qalloc(n)
    if n > 2:
        squin.broadcast.cz(q, squin.qalloc(3))
    for qubit in q:
        squin.y(qubit)


def test_a_branch_that_is_discarded_does_not_set_the_length():
    """Until ``n`` is known, the type of ``q`` says that it has three qubits."""
    assert _count(_unrolled(LeanUnroll, two_not_three), gate.Y) == 2


@pytest.mark.parametrize("stage", [NativeToPlace, PhysicalNativeToPlace])
def test_native_to_place_unrolls_a_loop_over_a_register(stage):
    got, expected = (
        stage(arch_spec=get_arch_spec()).emit(kernel)
        for kernel in (in_helper, in_helper_by_index)
    )
    assert len(got.callable_region.blocks) == 1
    assert _without_names(got) == _without_names(expected)
