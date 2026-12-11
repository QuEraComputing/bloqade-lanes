"""Lower bounds on forward steps per CZ layer (pure Python, stdlib only).

The bound is over every plan in which atoms not in the layer stay put (as the
router assumes), minimised over which atom of each pair moves, or, with
``allow_both``, whether both do.

It rests on one necessary condition of a step. Two atoms at ``(r1, c1)`` and
``(r2, c2)`` with ``r1 != r2`` and ``c1 != c2`` that move in the same step make
the AOD trap the crossings ``(r1, c2)`` and ``(r2, c1)`` too, on either axis, at
pickup and again at drop-off. If an atom that stays put sits on one of those
crossings, the two cannot depart together (pickup) or arrive together
(drop-off).

So the first steps of the movers must be distinct for every pair that
conflicts this way: at least ``omega(departure conflicts)`` steps, where omega is
the largest clique. A mover that must change both row and column needs two
legs, so it departs at or before step ``T - 1`` and arrives at or after step 2,
which adds one: ``T >= omega(conflicts among two-leg movers) + 1``. Plus the
trivial bound: one horizontal step always, and one vertical step when a pair
spans two rows.

When that bound is 1 (no pair spans rows) or 2 (some pair does), the plan's
shape is forced: a single horizontal step, or one horizontal and one vertical
step, with every leg fixed by the mover choice. ``forced_feasible`` then
builds those steps for every mover choice and both orders and checks them
exactly; if none is legal the bound rises by one. ``forced_feasible_both``
does the same when both atoms may move, searching over every pair site.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise, product

from conveyor import Grid, Site, apply_step, step_violation

Layer = Sequence[tuple[int, int]]


def max_clique(adj: dict[int, set[int]], nodes: Sequence[int]) -> int:
    """Clique number of the subgraph on ``nodes`` (small graphs)."""
    best = 0

    def grow(size: int, cand: set[int]) -> None:
        nonlocal best
        if not cand:
            best = max(best, size)
            return
        if size + len(cand) <= best:
            return
        for v in sorted(cand, key=lambda v: -len(adj[v] & cand)):
            if size + len(cand) <= best:
                return
            grow(size + 1, cand & adj[v])
            cand = cand - {v}

    grow(0, set(nodes))
    return best


def forced_feasible(grid: Grid, home: dict[int, Site], layer: Layer, T: int) -> bool:
    """Can the layer be done in exactly the forced T in {1, 2} steps?"""
    cross_row = any(home[a][0] != home[b][0] for a, b in layer)
    occ0 = {s: q for q, s in home.items()}
    for movers in product(*layer):
        legs = []
        for (a, b), m in zip(layer, movers):
            stay = b if m == a else a
            rs, cs = home[stay]
            legs.append((m, home[m], (rs, cs ^ 1)))
        if T == 1 and not cross_row:
            if step_violation(grid, occ0, "H", legs) is None:
                return True
            continue
        if T != 2 or not cross_row:
            return True  # not a forced shape: nothing to check
        for first in ("H", "V"):
            s1, s2 = [], []
            for m, (r0, c0), (r1, c1) in legs:
                if r0 == r1:
                    (s2 if first == "V" else s1).append((m, (r0, c0), (r1, c1)))
                elif first == "H":
                    s1.append((m, (r0, c0), (r0, c1)))
                    s2.append((m, (r0, c1), (r1, c1)))
                else:
                    s1.append((m, (r0, c0), (r1, c0)))
                    s2.append((m, (r1, c0), (r1, c1)))
            second = "V" if first == "H" else "H"
            occ = dict(occ0)
            if step_violation(grid, occ, first, s1) is not None:
                continue
            apply_step(occ, s1)
            if step_violation(grid, occ, second, s2) is None:
                return True
    return False


def _tone_map_ok(axis: str, moves: list[tuple[int, Site, Site]]) -> bool:
    f: dict[int, int] = {}
    for _, src, dst in moves:
        t0, t1 = (src[1], dst[1]) if axis == "H" else (src[0], dst[0])
        if f.setdefault(t0, t1) != t1:
            return False
    order = sorted(f.items())
    return all(a[1] < b[1] for a, b in pairwise(order))


def _crossings_ok(
    axis: str, moves: list[tuple[int, Site, Site]], fixed: dict[Site, int]
) -> bool:
    """No atom known to sit still at a pickup or drop-off crossing."""
    movers = {q for q, _, _ in moves}
    f: dict[int, int] = {}
    lines: set[int] = set()
    for _, src, dst in moves:
        if axis == "H":
            f[src[1]] = dst[1]
            lines.add(src[0])
        else:
            f[src[0]] = dst[0]
            lines.add(src[1])
    for line in lines:
        for t0, t1 in f.items():
            for t in (t0, t1):
                site = (line, t) if axis == "H" else (t, line)
                q = fixed.get(site)
                if q is not None and q not in movers:
                    return False
    return True


def forced_feasible_both(
    grid: Grid,
    home: dict[int, Site],
    layer: Layer,
    T: int,
    budget: int = 200_000,
) -> bool:
    """``forced_feasible`` when either or both atoms of a pair may move.

    Searches every way to serve each pair (one atom to the other's slot, or
    both to any pair site, either orientation) under the forced shape,
    pruning on tone maps and on atoms known to sit still at a crossing. Gives
    up (returns True, so no tightening) past ``budget`` search nodes.
    """
    cross_row = any(home[a][0] != home[b][0] for a, b in layer)
    if not ((T == 1 and not cross_row) or (T == 2 and cross_row)):
        return True
    participants = {q for p in layer for q in p}
    parked = {s: q for q, s in home.items() if q not in participants}
    pair_sites = [(r, c) for r in range(grid.rows) for c in range(0, grid.cols, 2)]
    gates = {frozenset(p) for p in layer}

    def serve(a: int, b: int) -> list[dict[int, Site]]:
        (ra, ca), (rb, cb) = home[a], home[b]
        out = [{a: (rb, cb + 1)}, {b: (ra, ca + 1)}]
        for r, c in pair_sites:
            if (r, c) in parked:
                continue
            if T == 1:
                if r != ra:
                    continue
                left, right = (a, b) if ca < cb else (b, a)
                opts = [{left: (r, c), right: (r, c + 1)}]
            else:
                opts = [{a: (r, c), b: (r, c + 1)}, {b: (r, c), a: (r, c + 1)}]
            for o in opts:
                o = {q: t for q, t in o.items() if t != home[q]}
                if len(o) == 2:
                    out.append(o)
        return out

    options = [serve(a, b) for a, b in layer]
    order = sorted(range(len(layer)), key=lambda i: len(options[i]))
    orders = [("H",)] if T == 1 else [("H", "V"), ("V", "H")]
    nodes = 0

    class Budget(Exception):
        pass

    def legs(q: int, dst: Site, seq: tuple[str, ...]):
        src = home[q]
        if seq == ("H",):
            return [(q, src, dst)], []
        if seq == ("H", "V"):
            mid = (src[0], dst[1])
        else:
            mid = (dst[0], src[1])
        first = [(q, src, mid)] if mid != src else []
        second = [(q, mid, dst)] if mid != dst else []
        return first, second

    def search(seq: tuple[str, ...]) -> bool:
        chosen: dict[int, Site] = {}
        decided_static: set[int] = set()

        def ok(full: bool) -> bool:
            s1: list = []
            s2: list = []
            for q, t in chosen.items():
                f1, f2 = legs(q, t, seq)
                s1 += f1
                s2 += f2
            # Atoms whose site during each step is known: parked atoms,
            # decided static pair atoms, and decided movers.
            fixed1 = dict(parked)
            for q in decided_static:
                fixed1[home[q]] = q
            for q in chosen:
                fixed1[home[q]] = q
            if s1 and not (
                _tone_map_ok(seq[0], s1) and _crossings_ok(seq[0], s1, fixed1)
            ):
                return False
            if len(seq) == 2:
                fixed2 = {
                    s: q for s, q in fixed1.items() if q not in {m for m, _, _ in s1}
                }
                for q, _, mid in s1:
                    fixed2[mid] = q
                if s2 and not (
                    _tone_map_ok(seq[1], s2) and _crossings_ok(seq[1], s2, fixed2)
                ):
                    return False
            if not full:
                return True
            # Exact replay plus the final pairing.
            occ = {s: q for q, s in home.items()}
            for axis, mv in zip(seq, (s1, s2)):
                if not mv:
                    continue
                if step_violation(grid, occ, axis, mv) is not None:
                    return False
                apply_step(occ, mv)
            for st, q in occ.items():
                o = occ.get((st[0], st[1] ^ 1))
                if o is not None and frozenset((q, o)) not in gates:
                    return False
            return all(occ.get(chosen.get(q, home[q])) == q for p in layer for q in p)

        def dfs(depth: int) -> bool:
            nonlocal nodes
            nodes += 1
            if nodes > budget:
                raise Budget
            if depth == len(order):
                return ok(full=True)
            i = order[depth]
            a, b = layer[i]
            for o in options[i]:
                targets = set(o.values())
                if any(t in parked for t in targets):
                    continue
                if any(t in chosen.values() for t in targets):
                    continue
                if any(home[s] in targets for s in decided_static):
                    continue
                stat = {a, b} - set(o)
                chosen.update(o)
                decided_static.update(stat)
                if ok(full=False) and dfs(depth + 1):
                    return True
                for q in o:
                    del chosen[q]
                decided_static.difference_update(stat)
            return False

        return dfs(0)

    try:
        return any(search(seq) for seq in orders)
    except Budget:
        return True


def layer_lower_bound(
    home: dict[int, Site],
    layer: Layer,
    *,
    allow_both: bool = False,
    grid: Grid | None = None,
) -> int:
    """Lower bound on forward steps; pass ``grid`` to run the forced check."""
    cols = grid.cols if grid is not None else None
    b = _clique_bound(home, layer, allow_both=allow_both, cols=cols)
    if grid is not None and b <= 2:
        check = forced_feasible_both if allow_both else forced_feasible
        if not check(grid, home, layer, b):
            b += 1
    return b


def _parked(q: int | None, gate_of: dict[int, int]) -> bool:
    """An atom outside the layer, which never moves."""
    return q is not None and q not in gate_of


def _clique_bound(
    home: dict[int, Site],
    layer: Layer,
    *,
    allow_both: bool = False,
    cols: int | None = None,
) -> int:
    occ = {s: q for q, s in home.items()}
    gate_of = {q: i for i, p in enumerate(layer) for q in p}
    cross_row = any(home[a][0] != home[b][0] for a, b in layer)
    base = 1 + cross_row

    # Option per gate: (movers, {mover: target or None}, two_leg movers).
    options: list[list[tuple[tuple[int, ...], dict[int, Site | None], set[int]]]] = []
    for a, b in layer:
        opts = []
        for m, stay in ((a, b), (b, a)):
            (rm, _), (rs, cs) = home[m], home[stay]
            opts.append(((m,), {m: (rs, cs ^ 1)}, {m} if rm != rs else set()))
        if allow_both:
            # Targets are left open (no arrival conflicts), which only drops
            # constraints. Both atoms can get away with one leg each only by
            # meeting on a corner (cross-row) or on a free pair site of their
            # row (same row), unless an atom outside the layer holds it;
            # otherwise one of the two needs two legs.
            (ra, ca), (rb, cb) = home[a], home[b]
            if ra != rb:
                spots = [(ra, cb), (rb, ca)]
            elif cols is not None:
                spots = [(ra, c) for c in range(0, cols, 2) if c not in (ca, cb)]
            else:
                spots = None  # grid unknown: assume a free pair site
            if spots is None or any(not _parked(occ.get(s), gate_of) for s in spots):
                opts.append(((a, b), {a: None, b: None}, set()))
            else:
                opts.append(((a, b), {a: None, b: None}, {a}))
                opts.append(((a, b), {a: None, b: None}, {b}))
        options.append(opts)

    choice: list[int | None] = [None] * len(layer)

    def static(q: int | None) -> bool:
        if q is None:
            return False
        i = gate_of.get(q)
        if i is None:
            return True  # not in this layer: never moves
        k = choice[i]
        return k is not None and q not in options[i][k][0]

    def conflict(s1: Site, s2: Site) -> bool:
        (r1, c1), (r2, c2) = s1, s2
        if r1 == r2 or c1 == c2:
            return False
        return static(occ.get((r1, c2))) or static(occ.get((r2, c1)))

    def bound() -> int:
        movers: list[int] = []
        targets: dict[int, Site | None] = {}
        two_leg: set[int] = set()
        for i, k in enumerate(choice):
            if k is None:
                continue
            ms, tg, tl = options[i][k]
            movers += ms
            targets.update(tg)
            two_leg |= tl
        dep: dict[int, set[int]] = {q: set() for q in movers}
        arr: dict[int, set[int]] = {q: set() for q in movers}
        for x, p in enumerate(movers):
            for q in movers[x + 1 :]:
                if conflict(home[p], home[q]):
                    dep[p].add(q)
                    dep[q].add(p)
                tp, tq = targets[p], targets[q]
                if tp is not None and tq is not None and conflict(tp, tq):
                    arr[p].add(q)
                    arr[q].add(p)
        out = base
        out = max(out, max_clique(dep, movers), max_clique(arr, movers))
        if two_leg:
            tl = sorted(two_leg)
            out = max(out, max_clique(dep, tl) + 1, max_clique(arr, tl) + 1)
        return out

    # Branch and bound: deciding more gates only turns atoms static, adds
    # movers, or adds two-leg movers, so a partial bound never decreases.
    order = sorted(range(len(layer)), key=lambda i: -len(options[i]))
    best = 10**9

    def dfs(depth: int) -> None:
        nonlocal best
        if best == base:
            return
        b = bound()
        if b >= best:
            return
        if depth == len(order):
            best = b
            return
        i = order[depth]
        for k in range(len(options[i])):
            choice[i] = k
            dfs(depth + 1)
        choice[i] = None

    dfs(0)
    return best
