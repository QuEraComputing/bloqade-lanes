"""Tools behind the note's §4.1: Gemini-like routing and the biclique toggle game.

The *toggle game* on a bipartite edge set ``E ⊆ cols × rows``: every edge holds
an atom that starts on the left and must end on the right. A forward shot moves
a biclique (a product ``C × R ⊆ E``) of left atoms right; a backward shot moves
a biclique of right atoms back. ``f(E)`` is the fewest shots. Always

    bc(E) <= f(E) <= bp(E)

(biclique cover and partition numbers): a forward-only plan is a partition, and
the shots holding each edge's last forward move cover ``E``.

By blocking every other site, routing on a Gemini-like spec contains this game
(:func:`gemini_toggle_instance`), and so does a single word bus
(:func:`word_bus_instance`). :func:`double_pinwheel` builds an edge set with
``f = 11 < bp = 13``: optimal routing there must move some atoms back.
"""

from __future__ import annotations

import itertools
import json
from collections import deque
from collections.abc import Callable, Iterable, Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from bloqade.lanes.bytecode._native import LocationAddress

from .model import RoutingInstance, RoutingModel

Cell = tuple[int, int]


def bicliques(edges: Iterable[Cell]) -> list[frozenset[Cell]]:
    """Every non-empty product ``C × R`` contained in ``edges``."""
    E = set(edges)
    cols = sorted({c for c, _ in E})
    nbr = {c: {r for (cc, r) in E if cc == c} for c in cols}
    out: set[frozenset[Cell]] = set()
    for k in range(1, len(cols) + 1):
        for C in itertools.combinations(cols, k):
            common = sorted(set.intersection(*(nbr[c] for c in C)))
            for m in range(1, len(common) + 1):
                for R in itertools.combinations(common, m):
                    out.add(frozenset((c, r) for c in C for r in R))
    return sorted(out, key=sorted)


def toggle_numbers(edges: Iterable[Cell]) -> tuple[int, int, int]:
    """``(f, bp, bc)`` by breadth-first search; for small edge sets only."""
    E = sorted(set(edges))
    index = {e: i for i, e in enumerate(E)}
    masks = [sum(1 << index[e] for e in b) for b in bicliques(E)]
    full = (1 << len(E)) - 1

    def bfs(start: int, goal: int, step: Callable[[int], list[int]]) -> int:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            s = queue.popleft()
            if s == goal:
                return dist[s]
            for t in step(s):
                if t not in dist:
                    dist[t] = dist[s] + 1
                    queue.append(t)
        raise AssertionError("goal unreachable")

    forward = lambda left: [left & ~b for b in masks if b & left == b]
    both = lambda left: forward(left) + [left | b for b in masks if b & left == 0]
    f = bfs(full, 0, both)
    bp = bfs(full, 0, forward)
    bc = bfs(0, full, lambda s: [s | b for b in masks if s | b != s])
    return f, bp, bc


def _ilp(edges: Iterable[Cell], exact: bool) -> int:
    E = sorted(set(edges))
    index = {e: i for i, e in enumerate(E)}
    parts = bicliques(E)
    if not exact:  # maximal bicliques suffice for a cover
        parts = [p for p in parts if not any(p < q for q in parts)]
    A = np.zeros((len(E), len(parts)))
    for j, p in enumerate(parts):
        for e in p:
            A[index[e], j] = 1
    res = milp(
        c=np.ones(len(parts)),
        constraints=LinearConstraint(A, 1.0, 1.0 if exact else np.inf),
        integrality=np.ones(len(parts)),
        bounds=Bounds(0, 1),
    )
    assert res.success, res.message
    return round(res.fun)


def partition_number(edges: Iterable[Cell]) -> int:
    """Biclique partition number (binary rank), by integer programming."""
    return _ilp(edges, exact=True)


def cover_number(edges: Iterable[Cell]) -> int:
    """Biclique cover number (Boolean rank), by integer programming."""
    return _ilp(edges, exact=False)


def toggle_plan_exists(
    edges: Iterable[Cell], horizon: int, forward_only: bool = False
) -> bool:
    """Whether the toggle game on ``edges`` has a plan of at most ``horizon`` shots."""
    from pysat.solvers import Solver

    E = sorted(set(edges))
    Eset = set(E)
    cols = sorted({c for c, _ in E})
    rows = sorted({r for _, r in E})
    ids: dict[tuple[object, ...], int] = {}

    def v(*key: object) -> int:
        return ids.setdefault(key, len(ids) + 1)

    clauses: list[list[int]] = []
    for e in E:
        clauses += [[-v("x", e, 0)], [v("x", e, horizon)]]
    for s in range(horizon):
        if forward_only:
            clauses.append([v("f", s)])
        for i in cols:
            for j in rows:
                if (i, j) not in Eset:
                    clauses.append([-v("c", i, s), -v("r", j, s)])
        for e in E:
            i, j = e
            a, fw = v("in", e, s), v("f", s)
            x0, x1 = v("x", e, s), v("x", e, s + 1)
            clauses += [
                [-a, v("c", i, s)],
                [-a, v("r", j, s)],
                [a, -v("c", i, s), -v("r", j, s)],
                [-a, -fw, -x0],
                [-a, -fw, x1],
                [-a, fw, x0],
                [-a, fw, -x1],
                [a, -x0, x1],
                [a, x0, -x1],
            ]
    with Solver(name="cadical195", bootstrap_with=clauses) as solver:
        return bool(solver.solve())


def double_pinwheel() -> tuple[frozenset[Cell], frozenset[Cell]]:
    """An edge set with ``bc = 10``, toggle value ``f = 11`` and ``bp = 13``.

    Two different pinwheel tilings of the same 3×3 core ``B``, each piece
    extended by a private column and row. Forwarding the five pieces of one
    tiling, pulling ``B`` back, and forwarding the five pieces of the other
    takes 11 shots; every partition of the 47 edges needs 13 pieces.
    Returns ``(E, B)``.
    """
    core = (1, 2, 3)
    tilings = (
        [({1, 2}, {1}), ({3}, {1, 2}), ({2, 3}, {3}), ({1}, {2, 3}), ({2}, {2})],
        [({2, 3}, {1}), ({1}, {1, 2}), ({1, 2}, {3}), ({3}, {2, 3}), ({2}, {2})],
    )
    E: set[Cell] = set()
    for t, tiling in enumerate(tilings):
        for i, (qc, qr) in enumerate(tiling):
            cols = qc | {10 + 20 * t + i}
            rows = qr | {20 + 20 * t + i}
            E |= {(c, r) for c in cols for r in rows}
    B = frozenset((c, r) for c in core for r in core)
    return frozenset(E), B


def word_bus_instance(edges: Iterable[Cell]) -> RoutingInstance:
    """The toggle game on ``edges`` as routing across one word bus.

    Word 0 holds the source grid and word 1 the same grid shifted down; the
    only bus maps word 0 to word 1. Every edge gets an atom crossing it; both
    ends of every other cell are blocked.
    """
    E = sorted(set(edges))
    cols = sorted({c for c, _ in E})
    rows = sorted({r for _, r in E})
    ci = {c: i for i, c in enumerate(cols)}
    ri = {r: j for j, r in enumerate(rows)}
    n, m = len(cols), len(rows)
    spec = {
        "version": "2.0",
        "words": [
            {"sites": [[i, j] for j in range(m) for i in range(n)]},
            {"sites": [[i, j + m] for j in range(m) for i in range(n)]},
        ],
        "zones": [
            {
                "name": "z",
                "grid": {
                    "x_start": 0.0,
                    "y_start": 0.0,
                    "x_spacing": [1.0] * (n - 1),
                    "y_spacing": [1.0] * (2 * m - 1),
                },
                "site_buses": [],
                "word_buses": [{"src": [0], "dst": [1]}],
                "words_with_site_buses": [],
                "sites_with_word_buses": list(range(n * m)),
                "entangling_pairs": [],
            }
        ],
        "zone_buses": [],
        "modes": [{"name": "default", "zones": [0], "bitstring_order": []}],
    }
    model = RoutingModel.from_json(json.dumps(spec))

    def site(cell: Cell) -> int:
        return ri[cell[1]] * n + ci[cell[0]]

    initial = {q: LocationAddress(0, 0, site(e)) for q, e in enumerate(E)}
    target = {q: LocationAddress(0, 1, site(e)) for q, e in enumerate(E)}
    return _with_everything_else_blocked(model, initial, target)


GEMINI_TOGGLE_COLUMNS = ((1, 0), (1, 6), (3, 2), (3, 4))
"""``(partner word slot, site)`` of the four usable columns in the physical spec.

Site bus 0 flips bit 0. Partner words ``4r+1`` use sites whose bits 1 and 2
have even parity, words ``4r+3`` odd parity, so no other hypercube edge and no
partner-to-partner lane joins two used sites.
"""


def gemini_toggle_instance(
    model: RoutingModel, edges: Iterable[Cell]
) -> RoutingInstance:
    """The toggle game on ``edges ⊆ 4 × 5`` inside the Gemini physical spec.

    Column ``i`` is :data:`GEMINI_TOGGLE_COLUMNS[i]`, row ``r`` is the grid row.
    Every location not used by an edge is blocked, which removes all home
    words and so every row-changing lane.
    """
    initial: dict[int, LocationAddress] = {}
    target: dict[int, LocationAddress] = {}
    for q, (ci, r) in enumerate(sorted(set(edges))):
        slot, s = GEMINI_TOGGLE_COLUMNS[ci]
        initial[q] = LocationAddress(0, 4 * r + slot, s)
        target[q] = LocationAddress(0, 4 * r + slot, s ^ 1)
    return _with_everything_else_blocked(model, initial, target)


def _with_everything_else_blocked(
    model: RoutingModel,
    initial: Mapping[int, LocationAddress],
    target: Mapping[int, LocationAddress],
) -> RoutingInstance:
    keep = {a.encode() for a in initial.values()} | {
        a.encode() for a in target.values()
    }
    blocked = [loc for loc in model.locations if loc.encode() not in keep]
    return RoutingInstance.from_addresses(model, initial, target, blocked)
