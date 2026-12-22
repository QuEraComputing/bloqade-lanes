"""``AggressiveUnroll`` without the work it repeats for nothing."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from bloqade.rewrite.passes import AggressiveUnroll
from kirin import ir, types
from kirin.analysis import const
from kirin.dialects import ilist, py, scf
from kirin.dialects.scf.unroll import ForLoop, PickIfElse
from kirin.rewrite import (
    CFGCompactify,
    Chain,
    CommonSubexpressionElimination,
    DeadCodeElimination,
    Fixpoint,
    Inline,
    Walk,
)
from kirin.rewrite.abc import RewriteResult


def _has_branches(mt: ir.Method) -> bool:
    """Whether a region anywhere in ``mt`` has more than one block."""
    return any(len(region.blocks) > 1 for s in mt.code.walk() for region in s.regions)


def _stated_lengths(mt: ir.Method) -> dict[ir.SSAValue, int]:
    """The length of each argument of ``mt`` that is a list, if its type states it."""
    lengths: dict[ir.SSAValue, int] = {}
    for arg in mt.args:
        type_ = arg.type
        if isinstance(type_, types.Generic) and type_.is_subseteq(ilist.IListType):
            length = type_.vars[1]
            if isinstance(length, types.Literal) and isinstance(length.data, int):
                lengths[arg] = length.data
    return lengths


def _length(stmt: ir.Statement, lengths: Mapping[ir.SSAValue, int]) -> int | None:
    """The length of the list that ``stmt`` creates, given those of earlier lists.

    Not what the type of the list states. That is inferred, which can go wrong, for
    example if the list has another length in a branch.
    """
    if isinstance(stmt, ilist.New):
        return len(stmt.values)
    if isinstance(stmt, py.Constant):  # `Fold` makes one of `[]`, for example.
        data = stmt.value.unwrap()
        return len(data) if isinstance(data, ilist.IList) else None
    if isinstance(stmt, py.assign.Alias):
        return lengths.get(stmt.value)
    if isinstance(stmt, py.binop.Add) and stmt.lhs in lengths and stmt.rhs in lengths:
        return lengths[stmt.lhs] + lengths[stmt.rhs]
    if isinstance(stmt, py.GetItem) and stmt.obj in lengths:
        index = stmt.index.hints.get("const")
        if isinstance(index, const.Value) and isinstance(index.data, slice):
            try:
                return len(range(lengths[stmt.obj])[index.data])
            except (TypeError, ValueError):  # Not a valid slice, for example `[::0]`.
                return None
    return None


def _unroll_list_loops(
    mt: ir.Method, argument_lengths: Mapping[ir.SSAValue, int]
) -> RewriteResult:
    """Unroll the loops over a list whose length is known, though not its elements.

    Not those inside a branch or another loop, or over a list that comes out of one,
    even unchanged. They get their turn once that branch or loop is resolved.
    """
    result = RewriteResult()
    lengths = dict(argument_lengths)
    for block in mt.callable_region.blocks:
        for stmt in list(block.stmts):
            if not isinstance(stmt, scf.For):
                if (length := _length(stmt, lengths)) is not None:
                    lengths[stmt.results[0]] = length
                continue
            if (length := lengths.get(stmt.iterable)) is None:
                continue
            # `ForLoop` would drop all but the first block of the body.
            if len(stmt.body.blocks) != 1:
                continue
            # Does nothing if the iterable is not typed as a list, or not yet.
            if not ilist.rewrite.ToRangeFor().rewrite(stmt).has_done_something:
                continue
            # `ForLoop` needs the indices, which `Fold` would only find out later.
            indices = ilist.IList(range(length), elem=types.Int)
            stmt.iterable.hints["const"] = const.Value(indices)
            result = ForLoop().rewrite(stmt).join(result)
    return result


@dataclass
class LeanUnroll(AggressiveUnroll):
    """Does what ``AggressiveUnroll`` does in less time, and unrolls more loops.

    Each iteration of ``AggressiveUnroll`` folds twice and infers types twice. Here
    the second run is skipped if the first shows that it would not do anything. This
    alone does not change the result, down to the order of the statements.

    ``AggressiveUnroll`` leaves ``for q in register`` a loop even if the length of the
    register is known, unlike ``for i in range(len(register))``. Here both are unrolled,
    if the register is a list of known elements, an argument of ``fixpoint``'s kernel
    whose type states the length, or a slice or sum of these. The type of an argument has
    to be right. Unrolling can narrow it, so it need not be for a kernel that was
    unrolled before.
    """

    _argument_lengths: dict[ir.SSAValue, int] = field(
        default_factory=dict, init=False, repr=False
    )

    def fixpoint(self, mt: ir.Method, max_iter: int = 32) -> RewriteResult:
        # Not in `unsafe_run`, which can narrow the types of the arguments.
        self._argument_lengths = _stated_lengths(mt)
        return super().fixpoint(mt, max_iter)

    def unsafe_run(self, mt: ir.Method) -> RewriteResult:
        # The steps of `AggressiveUnroll.unsafe_run`, with those of `UnrollScf`
        # spelled out and one added, for loops over a list.
        result = self.fold.unsafe_run(mt)
        result = Walk(PickIfElse()).rewrite(mt.code).join(result)
        result = Walk(ForLoop()).rewrite(mt.code).join(result)
        result = _unroll_list_loops(mt, self._argument_lengths).join(result)
        # This `Fold` has no rule that the first lacks, except that it simplifies
        # the CFG, which takes more than one block.
        if result != RewriteResult() or _has_branches(mt):
            result = self.scf_unroll.fold.unsafe_run(mt).join(result)
        self._infer_types(mt)
        unroll = Chain(ilist.rewrite.ConstList2IList(), ilist.rewrite.Unroll())
        result = Walk(unroll).rewrite(mt.code).join(result)
        result = Walk(Inline(self.inline_heuristic)).rewrite(mt.code).join(result)
        result = Walk(Fixpoint(CFGCompactify())).rewrite(mt.code).join(result)
        result = self.canonicalize_ilist.fixpoint(mt).join(result)
        rule = Chain(CommonSubexpressionElimination(), DeadCodeElimination())
        return Walk(rule).rewrite(mt.code).join(result)

    def _infer_types(self, mt: ir.Method) -> None:
        """Returns nothing, because new types alone are no reason to iterate again."""
        # `TypeInfer` does not report a change of these two, and a kernel that calls
        # itself reads them.
        before = mt.inferred, mt.self_type
        result = self.scf_unroll.typeinfer.unsafe_run(mt)
        if result != RewriteResult() or before != (mt.inferred, mt.self_type):
            self.typeinfer.unsafe_run(mt)
