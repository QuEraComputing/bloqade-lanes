"""No-return routing on the conveyor grid (pure Python, stdlib only).

Atoms have no fixed home: each CZ layer starts from the configuration the
previous one left, and only the moves into the layer's CZ configuration are
paid. The rules per layer:

- every pair of the layer ends on one CZ pair site ``(r, 2k), (r, 2k+1)``;
- no other pair site holds two atoms (that would be an accidental CZ), so a
  pair left over from an earlier layer must be broken up when it is not a gate
  again, which can force atoms outside the layer to move ("evictions");
- step legality is the palindrome model's, with ``Grid.strict_dropoff``
  optional: without a return trip only the sites atoms land on must be free.

Per layer a hill-climb chooses how each pair is served: it stays if already
together, one atom joins the other, or (``both``) both meet on a corner or a
free pair site. Evictions are then placed greedily. Plans are scored by the
router plus ``lookahead`` times a closed-form estimate of the next layer's
steps from the configuration the plan leaves behind.

With ``lazy`` the initial layout is kept as a home that atoms need not return
to: a plan may also have a pair meet at a home slot (the palindrome meeting)
and send displaced idle atoms home, so returns are paid only when they help
and share steps with the next layer's moves.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise

from conveyor import (
    Grid,
    RoutingError,
    Site,
    Step,
    apply_step,
    disorder,
    route_targets,
    step_violation,
)
from layout import _chains, _row_map_groups

Layer = Sequence[tuple[int, int]]
Pos = dict[int, Site]


def mate(s: Site) -> Site:
    return (s[0], s[1] ^ 1)


def is_paired(pos: Pos, a: int, b: int) -> bool:
    return pos[a][0] == pos[b][0] and pos[a][1] ^ 1 == pos[b][1]


# --- options per pair -----------------------------------------------------------


def gate_options(
    grid: Grid, pos: Pos, a: int, b: int, both: bool, home: Pos | None = None
) -> tuple[list[dict[int, Site]], dict]:
    """Ways to serve one pair, as {qubit: target} for the atoms that move.

    Returns the options and a label -> index map for the uniform start rules:
    ``("join", m)`` (m joins its partner where it is now) and, with ``home``,
    ``("home", m)`` (the partner goes home and m joins it there, the
    palindrome-style meeting).
    """
    if is_paired(pos, a, b):
        return [{}], {"stay": 0}
    pa, pb = pos[a], pos[b]
    raw: list[tuple[object, dict[int, Site]]] = [
        (("join", a), {a: mate(pb)}),
        (("join", b), {b: mate(pa)}),
    ]
    if home is not None:
        raw.append((("home", a), {b: home[b], a: mate(home[b])}))
        raw.append((("home", b), {a: home[a], b: mate(home[a])}))
    if both:
        # Corner: v moves only vertically into h's row, h only horizontally
        # beside it.
        for v, h in ((a, b), (b, a)):
            (rv, cv), (rh, _) = pos[v], pos[h]
            if rv != rh:
                site = (rh, cv)
                raw.append(("both", {v: site, h: mate(site)}))
        mid = (pa[1] + pb[1]) / 2
        for r in sorted({pa[0], pb[0]}):
            evens = sorted(range(0, grid.cols, 2), key=lambda c: (abs(c - mid), c))
            for c in evens[:2]:
                if pa[0] == pb[0]:
                    left, right = (a, b) if pa[1] < pb[1] else (b, a)
                    raw.append(("both", {left: (r, c), right: (r, c + 1)}))
                else:
                    raw.append(("both", {a: (r, c), b: (r, c + 1)}))
                    raw.append(("both", {b: (r, c), a: (r, c + 1)}))
    out: list[dict[int, Site]] = []
    labels: dict = {}
    for label, o in raw:
        o = {q: t for q, t in o.items() if t != pos[q]}
        if not o:
            continue
        if o not in out:
            out.append(o)
        labels.setdefault(label, out.index(o))
    return out, labels


def complete_plan(
    grid: Grid,
    pos: Pos,
    layer: Layer,
    gate_targets: dict[int, Site],
    home: Pos | None = None,
) -> tuple[dict[int, Site] | None, int]:
    """Add evictions so the layer's configuration is legal.

    ``gate_targets`` may also send idle atoms home. Other idle atoms move only
    when a gate atom needs their site, or when two of them would share a pair
    site. They go home when it is free (with ``home``), else to the nearest
    site whose pair site is empty, preferring one reachable in a single leg.
    Returns ``(targets, 0)``, or ``(None, conflicts)`` with the number of
    clashes (two movers on one site, or a target held by a gate atom that is
    not moving), so a search can climb out of infeasible plans.
    """
    gate_atoms = {q for p in layer for q in p}
    conflicts = len(gate_targets) - len(set(gate_targets.values()))
    targets = dict(gate_targets)
    still = {pos[q]: q for q in pos if q not in targets}
    evict: list[int] = []
    for t in set(gate_targets.values()):
        o = still.get(t)
        if o is None:
            continue
        if o in gate_atoms:
            conflicts += 1  # a gate atom that is not moving holds the target
            continue
        evict.append(o)
        del still[t]
    if conflicts:
        return None, conflicts
    final = dict(still)
    for q, t in gate_targets.items():
        final[t] = q
    # Leftover pairs among atoms outside the layer: one of each must go.
    for s, q in sorted(still.items()):
        if q in gate_atoms or q in evict:
            continue
        o = final.get(mate(s))
        if o is not None and o not in gate_atoms and o not in evict and q < o:
            evict.append(
                min(q, o, key=lambda x: (_eviction_cost(grid, pos, final, x), x))
            )
    for q in evict:
        if final.get(pos[q]) == q:  # a gate atom may already hold the site
            del final[pos[q]]
    for q in sorted(evict, key=lambda x: pos[x]):
        site = None
        if home is not None:
            h = home[q]
            if h != pos[q] and h not in final and mate(h) not in final:
                site = h
        if site is None:
            site = _isolated_site(grid, pos[q], final)
        if site is None:
            return None, 1
        targets[q] = site
        final[site] = q
    # Final sanity: only gate pairs share a pair site.
    gates = {frozenset(p) for p in layer}
    bad = sum(
        1
        for s, q in final.items()
        if (o := final.get(mate(s))) is not None and frozenset((q, o)) not in gates
    )
    if bad:
        return None, bad
    return targets, 0


def _isolated_site(grid: Grid, src: Site, final: dict[Site, int]) -> Site | None:
    best: tuple | None = None
    for r in range(grid.rows):
        for c in range(grid.cols):
            t = (r, c)
            if t == src or t in final or mate(t) in final:
                continue
            legs = (r != src[0]) + (c != src[1])
            key = (legs, abs(r - src[0]) + abs(c - src[1]), t)
            if best is None or key < best:
                best = key
    return None if best is None else best[2]


def _eviction_cost(grid: Grid, pos: Pos, final: dict[Site, int], q: int) -> int:
    site = _isolated_site(grid, pos[q], {s: x for s, x in final.items() if x != q})
    if site is None:
        return 10**6
    return (site[0] != pos[q][0]) + (site[1] != pos[q][1])


# --- closed-form estimate of a layer from a configuration ----------------------


def estimate_from(pos: Pos, layer: Layer) -> int:
    """x-first estimate: horizontal chains per row plus vertical groups."""

    def est(movers: list[int | None]) -> int:
        h_by_row: dict[int, list[tuple[int, int]]] = defaultdict(list)
        v: list[tuple[int, int]] = []
        for (a, b), m in zip(layer, movers):
            if m is None:
                continue
            stay = b if m == a else a
            (r0, c0), (r1, c1) = pos[m], mate(pos[stay])
            if c0 != c1:
                h_by_row[r0].append((c0, c1))
            if r0 != r1:
                v.append((r0, r1))
        h = sum(_chains(x) for x in h_by_row.values())
        return h + (_row_map_groups(v) if v else 0)

    movers: list[int | None] = [None if is_paired(pos, a, b) else a for a, b in layer]
    alt = [None if m is None else b for m, (_, b) in zip(movers, layer)]
    best, cost = min(((movers, est(movers)), (alt, est(alt))), key=lambda x: x[1])
    improved = True
    while improved:
        improved = False
        for i, (a, b) in enumerate(layer):
            if best[i] is None:
                continue
            trial = list(best)
            trial[i] = b if trial[i] == a else a
            if (c := est(trial)) < cost:
                best, cost, improved = trial, c, True
    return cost


# --- per-layer plan -------------------------------------------------------------


def plan_layer(
    grid: Grid,
    pos: Pos,
    layer: Layer,
    next_layer: Layer | None,
    *,
    both: bool = False,
    lookahead: float = 0.0,
    rounds: int = 3,
    home: Pos | None = None,
) -> dict[int, Site]:
    """Hill-climb over how each pair is served (and, with ``home``, whether
    each displaced idle atom goes home), scored by the router."""
    units: list[list[dict[int, Site]]] = []
    labels: list[dict] = []
    for a, b in layer:
        opts, lab = gate_options(grid, pos, a, b, both, home)
        units.append(opts)
        labels.append(lab)
    gate_atoms = {q for p in layer for q in p}
    idle_away = (
        [q for q in sorted(pos) if q not in gate_atoms and pos[q] != home[q]]
        if home is not None
        else []
    )
    for q in idle_away:
        units.append([{}, {q: home[q]}])  # type: ignore[index]
        labels.append({"stay": 0, "home": 1})
    cache: dict[tuple[int, ...], tuple] = {}

    def build(choice: Sequence[int]) -> tuple[dict[int, Site] | None, int]:
        gt: dict[int, Site] = {}
        for i, k in enumerate(choice):
            for q, t in units[i][k].items():
                if q in gt and gt[q] != t:
                    return None, 1
                gt[q] = t
        return complete_plan(grid, pos, layer, gt, home)

    def score(choice: Sequence[int]) -> tuple:
        """Feasible plans first; infeasible ones ranked by their conflicts."""
        key = tuple(choice)
        if key in cache:
            return cache[key]
        targets, conflicts = build(choice)
        out: tuple = (1, conflicts, 0, 0, 0)
        if targets is not None:
            try:
                n = len(route_targets(grid, pos, targets))
            except RoutingError:
                n = None
            if n is not None:
                ahead = 0
                if lookahead and next_layer:
                    after = dict(pos)
                    after.update(targets)
                    ahead = estimate_from(after, next_layer)
                total = n + lookahead * ahead
                out = (0, total, n, disorder(pos, targets), len(targets))
        cache[key] = out
        return out

    rules = (
        lambda a, b: a,
        lambda a, b: b,
        lambda a, b: min((a, b), key=lambda q: (pos[q][1], pos[q][0])),
        lambda a, b: max((a, b), key=lambda q: (pos[q][1], pos[q][0])),
        lambda a, b: min((a, b), key=lambda q: pos[q]),
        lambda a, b: max((a, b), key=lambda q: pos[q]),
    )

    def start(rule, style: str) -> list[int]:
        out = []
        for lab, (a, b) in zip(labels, layer):
            m = rule(a, b)
            out.append(lab.get((style, m), lab.get(("join", m), 0)))
        out += [1 if style == "home" else 0] * len(idle_away)
        return out

    styles = ("join", "home") if home is not None else ("join",)
    starts = [start(rule, style) for rule in rules for style in styles]
    best = min(starts, key=score)
    best_score = score(best)
    for _ in range(rounds):
        improved = False
        for i, opts in enumerate(units):
            for k in range(len(opts)):
                if k == best[i]:
                    continue
                trial = list(best)
                trial[i] = k
                sc = score(trial)
                if sc < best_score:
                    best, best_score, improved = trial, sc, True
        if not improved:
            break
    targets, _ = build(best)
    if targets is None or best_score[0]:
        if not both:
            # One-mover options can box each other in; let pairs meet
            # elsewhere rather than fail.
            return plan_layer(
                grid,
                pos,
                layer,
                next_layer,
                both=True,
                lookahead=lookahead,
                rounds=rounds,
                home=home,
            )
        raise RoutingError("no legal plan for the layer")
    return targets


def run_sequence(
    grid: Grid,
    init: Pos,
    layers: Sequence[Layer],
    *,
    both: bool = False,
    lookahead: float = 0.0,
    pilot: int = 0,
    rounds: int = 3,
    lazy: bool = False,
) -> list[list[Step]]:
    """Plan and route every layer in order, each from the last one's result.

    With ``lazy`` the initial layout stays as a home: plans may send atoms
    back to it, sharing steps with the layer's other moves.
    """
    pos = dict(init)
    home = dict(init) if lazy else None
    out: list[list[Step]] = []
    for i, layer in enumerate(layers):
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        targets = plan_layer(
            grid,
            pos,
            layer,
            nxt,
            both=both,
            lookahead=lookahead,
            rounds=rounds,
            home=home,
        )
        steps = route_targets(grid, pos, targets)
        if pilot:
            alt = route_targets(grid, pos, targets, pilot=pilot)
            if len(alt) < len(steps):
                steps = alt
        occ = {s: q for q, s in pos.items()}
        for st in steps:
            apply_step(occ, st.moves)
        pos = {q: s for s, q in occ.items()}
        assert all(pos[q] == t for q, t in targets.items())
        out.append(steps)
    return out


# --- independent checker and bound ---------------------------------------------


def check_sequence(
    grid: Grid, init: Pos, layers: Sequence[Layer], plan: Sequence[Sequence[Step]]
) -> None:
    """Replay the whole sequence; raise AssertionError on any fault."""
    assert len(plan) == len(layers)
    occ = {s: q for q, s in init.items()}
    assert len(occ) == len(init), "two atoms share a starting site"
    for i, (layer, steps) in enumerate(zip(layers, plan)):
        for j, st in enumerate(steps):
            why = step_violation(grid, occ, st.axis, st.moves)
            assert why is None, f"layer {i} step {j}: {why}"
            apply_step(occ, st.moves)
        pos = {q: s for s, q in occ.items()}
        gates = {frozenset(p) for p in layer}
        for a, b in layer:
            assert is_paired(pos, a, b), f"layer {i}: pair {a},{b} apart"
        for s, q in occ.items():
            o = occ.get(mate(s))
            if o is not None:
                assert frozenset((q, o)) in gates, f"layer {i}: stray CZ q{q},q{o}"


def sequence_lower_bound(layers: Sequence[Layer]) -> int:
    """Layers that need at least one step, from any even-column start.

    After a layer's CZ, the only pair sites holding two atoms are that
    layer's gates. So the next layer needs a step if it has a new pair, or if
    an old pair is not a gate again (it must be broken up). The first layer
    always needs one: no two atoms start on one pair site.
    """
    lb = 1 if layers and layers[0] else 0
    for prev, cur in pairwise(layers):
        if {frozenset(p) for p in prev} != {frozenset(p) for p in cur}:
            lb += 1
    return lb
