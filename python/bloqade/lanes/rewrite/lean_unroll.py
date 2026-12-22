"""``AggressiveUnroll`` without the work it repeats for nothing."""

from dataclasses import dataclass

from bloqade.rewrite.passes import AggressiveUnroll
from kirin import ir
from kirin.dialects import ilist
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


@dataclass
class LeanUnroll(AggressiveUnroll):
    """Does what ``AggressiveUnroll`` does, in less time.

    Each iteration of ``AggressiveUnroll`` folds twice and infers types twice. Here
    the second run is skipped if the first shows that it would not do anything. The
    result is the same, down to the order of the statements.
    """

    def unsafe_run(self, mt: ir.Method) -> RewriteResult:
        # The steps of `AggressiveUnroll.unsafe_run`, with those of `UnrollScf`
        # spelled out.
        result = self.fold.unsafe_run(mt)
        result = Walk(PickIfElse()).rewrite(mt.code).join(result)
        result = Walk(ForLoop()).rewrite(mt.code).join(result)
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
