"""Exact minimum forward steps for tiny layers, by breadth-first search.

Only for validating bounds and heuristics on small grids: it enumerates every
legal step (any subset of movable atoms, any order-preserving tone map).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations

from conveyor import Grid, Site, apply_step, step_violation


def _steps_from(grid: Grid, occ: dict[Site, int], movable: Sequence[int]):
    pos = {q: s for s, q in occ.items()}
    for axis in ("H", "V"):
        n_tones = grid.cols if axis == "H" else grid.rows
        for k in range(1, len(movable) + 1):
            for S in combinations(movable, k):
                srcs = [pos[q] for q in S]
                tones = sorted({s[1] if axis == "H" else s[0] for s in srcs})
                for dst in combinations(range(n_tones), len(tones)):
                    f = dict(zip(tones, dst))
                    if any(f[t] == t for t in tones):
                        continue
                    moves = []
                    for q, (r, c) in zip(S, srcs):
                        d = (r, f[c]) if axis == "H" else (f[r], c)
                        moves.append((q, (r, c), d))
                    if step_violation(grid, occ, axis, moves) is None:
                        yield moves


def min_steps(
    grid: Grid,
    home: dict[int, Site],
    movable: Sequence[int],
    goal: Callable[[dict[int, Site]], bool],
    max_depth: int = 6,
) -> int | None:
    start = {s: q for q, s in home.items()}
    key0 = tuple(sorted((q, home[q]) for q in movable))
    if goal(dict(home)):
        return 0
    frontier = [start]
    seen = {key0}
    for depth in range(1, max_depth + 1):
        nxt = []
        for occ in frontier:
            for moves in _steps_from(grid, occ, movable):
                new = dict(occ)
                apply_step(new, moves)
                pos = {q: s for s, q in new.items()}
                key = tuple(sorted((q, pos[q]) for q in movable))
                if key in seen:
                    continue
                seen.add(key)
                if goal(pos):
                    return depth
                nxt.append(new)
        frontier = nxt
    return None


def paired(layer: Sequence[tuple[int, int]]) -> Callable[[dict[int, Site]], bool]:
    """Goal: every pair on one CZ pair site, and no other atom pairs up."""
    gates = {frozenset(p) for p in layer}

    def goal(pos: dict[int, Site]) -> bool:
        for a, b in layer:
            (ra, ca), (rb, cb) = pos[a], pos[b]
            if not (ra == rb and ca // 2 == cb // 2 and ca != cb):
                return False
        occ = {s: q for q, s in pos.items()}
        for s, q in occ.items():
            o = occ.get((s[0], s[1] ^ 1))
            if o is not None and frozenset((q, o)) not in gates:
                return False
        return True

    return goal
