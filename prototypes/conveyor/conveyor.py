"""Router prototype for a conveyor-bus grid. Pure Python, stdlib only.

Model
-----
Sites form an ``rows x cols`` grid. Columns ``(2k, 2k+1)`` are CZ pairs; home
sites are the even columns (the physical Gemini convention), so the odd column
of every pair is free at home.

One *step* is a single AOD operation along one axis. For a horizontal step the
AOD selects a set of rows ``R`` and source columns ``C`` and moves each column
tone ``c`` to ``f(c)``, with ``f`` strictly increasing (tones cannot cross or
merge). The shift is *not* rigid: every tone may move by its own amount. Every
step costs the same, so the objective is the step count. A vertical step is the
same with rows and columns swapped.

Legality of a step, with ``S`` the atoms it moves:

1. *Pickup*: every occupied site in ``R x C`` is in ``S`` (no stowaways).
2. *Separable*: atoms sharing a source tone share its destination tone.
3. *Order*: ``f`` is strictly increasing.
4. *Drop-off*: every site in ``R x f(C)`` is empty or vacated by ``S``. This
   both prevents landing on an atom and keeps the step reversible: under
   palindrome moves the return replays the step backwards, and its pickup
   crossings are exactly these sites. With ``Grid.strict_dropoff`` off (for
   plans without returns), only the sites atoms land on must be free.
5. Optional: one tone parity per step (at both ends, so the return is legal
   too), and an AOD tone capacity.

Palindrome: each CZ layer goes home -> CZ configuration -> home by replaying
the forward steps in reverse, so a layer costs ``2 * len(forward_steps)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

Site = tuple[int, int]  # (row, col)
Move = tuple[int, Site, Site]  # (qubit, src, dst)


@dataclass(frozen=True)
class Grid:
    rows: int = 5
    cols: int = 32
    parity_split: bool = False
    """Only one tone parity per step, at the source and at the destination."""
    max_tones: int | None = None
    """AOD capacity: most tones per axis in one step (None = unlimited)."""
    strict_dropoff: bool = True
    """No still atom at any drop-off crossing, landing or not. Palindrome needs
    this (the return picks up there); without returns only the sites atoms
    actually land on must be free."""

    def in_bounds(self, site: Site) -> bool:
        return 0 <= site[0] < self.rows and 0 <= site[1] < self.cols


@dataclass(frozen=True)
class Step:
    axis: str  # "H" or "V"
    moves: tuple[Move, ...]


# --- axis helpers ---------------------------------------------------------
# For H: line = row, tone = column. For V: line = column, tone = row.


def _line(axis: str, s: Site) -> int:
    return s[0] if axis == "H" else s[1]


def _tone(axis: str, s: Site) -> int:
    return s[1] if axis == "H" else s[0]


def _site(axis: str, line: int, tone: int) -> Site:
    return (line, tone) if axis == "H" else (tone, line)


def leg_axis(a: Site, b: Site) -> str | None:
    if a == b:
        return None
    if a[0] == b[0]:
        return "H"
    if a[1] == b[1]:
        return "V"
    raise ValueError(f"leg {a}->{b} is not axis-aligned")


# --- step legality (shared by router and checker) ---------------------------


def step_violation(
    grid: Grid, occ: dict[Site, int], axis: str, moves: Sequence[Move]
) -> str | None:
    """Return why ``moves`` is not one legal step from ``occ``, or None."""
    if not moves:
        return "empty step"
    movers = {q for q, _, _ in moves}
    if len(movers) != len(moves):
        return "qubit moved twice"
    f: dict[int, int] = {}
    lines: set[int] = set()
    for q, src, dst in moves:
        if occ.get(src) != q:
            return f"q{q} is not at {src}"
        if not grid.in_bounds(dst):
            return f"q{q} lands off grid at {dst}"
        if leg_axis(src, dst) != axis:
            return f"q{q} {src}->{dst} is not an {axis} move"
        t0, t1 = _tone(axis, src), _tone(axis, dst)
        if f.setdefault(t0, t1) != t1:
            return f"tone {t0} sent to two places"
        lines.add(_line(axis, src))
    order = sorted(f.items())
    for (_, a), (_, b) in pairwise(order):
        if a >= b:
            return "tones cross or merge"
    # Both ends: the palindrome return picks up from the destination tones.
    if grid.parity_split and (
        len({t % 2 for t in f}) > 1 or len({t % 2 for t in f.values()}) > 1
    ):
        return "mixed tone parity"
    if grid.max_tones is not None and (
        len(f) > grid.max_tones or len(lines) > grid.max_tones
    ):
        return "over AOD capacity"
    for line in lines:
        for t0, t1 in f.items():
            q = occ.get(_site(axis, line, t0))
            if q is not None and q not in movers:
                return f"stowaway q{q} at pickup {_site(axis, line, t0)}"
            q = occ.get(_site(axis, line, t1))
            lands = occ.get(_site(axis, line, t0)) is not None
            if q is not None and q not in movers and (grid.strict_dropoff or lands):
                return f"q{q} at drop-off {_site(axis, line, t1)}"
    return None


def apply_step(occ: dict[Site, int], moves: Iterable[Move]) -> None:
    moves = list(moves)
    for q, src, _ in moves:
        assert occ.pop(src) == q
    for q, _, dst in moves:
        assert dst not in occ
        occ[dst] = q


def reverse_step(step: Step) -> Step:
    return Step(step.axis, tuple((q, dst, src) for q, src, dst in step.moves))


# --- the router ---------------------------------------------------------------


class RoutingError(RuntimeError):
    pass


@dataclass
class LayerRouter:
    """Route movers from ``home`` to their targets in few legal steps."""

    grid: Grid
    home: dict[int, Site]
    targets: dict[int, Site]
    route_policy: str = "smart"  # "smart" | "hv" | "vh"
    seeds: int | None = None  # seeds tried per step (None = all)
    routes: dict[int, list[Site]] | None = None
    """Explicit waypoints per mover; movers left out get ``route_policy``."""

    def __post_init__(self) -> None:
        self.pos = dict(self.home)
        self.occ = {s: q for q, s in self.pos.items()}
        if len(self.occ) != len(self.pos):
            raise ValueError("two qubits share a home site")
        self.legs: dict[int, list[Site]] = {}
        self.target_owner = {t: q for q, t in self.targets.items()}
        for q in self.targets:
            given = (self.routes or {}).get(q)
            self.legs[q] = list(given) if given is not None else self._initial_route(q)

    def clone(self) -> LayerRouter:
        new = object.__new__(LayerRouter)
        new.__dict__.update(self.__dict__)
        new.pos = dict(self.pos)
        new.occ = dict(self.occ)
        new.legs = {q: list(v) for q, v in self.legs.items()}
        return new

    # -- route choice --

    def _corner_ok(self, q: int, corner: Site) -> bool:
        owner = self.target_owner.get(corner)
        occupant = self.occ.get(corner)
        # A corner held by an atom that never moves blocks the route for good.
        return (owner is None or owner == q) and (
            occupant is None or occupant in self.targets
        )

    def _initial_route(self, q: int) -> list[Site]:
        src, dst = self.pos[q], self.targets[q]
        if src == dst:
            return []
        if src[0] == dst[0] or src[1] == dst[1]:
            return [dst]
        hv = (src[0], dst[1])
        vh = (dst[0], src[1])
        if self.route_policy == "hv":
            return [hv, dst]
        if self.route_policy == "vh":
            return [vh, dst]
        if self._corner_ok(q, hv) and self.occ.get(hv) is None:
            return [hv, dst]
        if self._corner_ok(q, vh) and self.occ.get(vh) is None:
            return [vh, dst]
        if self._corner_ok(q, hv):
            return [hv, dst]
        if self._corner_ok(q, vh):
            return [vh, dst]
        return [hv, dst]

    def _free_waypoint(self, q: int, s: Site) -> bool:
        if not self.grid.in_bounds(s):
            return False
        owner = self.target_owner.get(s)
        return self.occ.get(s) is None and (owner is None or owner == q)

    def _reroute(self, q: int) -> list[Site] | None:
        """A fresh route from q's position whose waypoints are free now."""
        p, t = self.pos[q], self.targets[q]
        options: list[list[Site]] = []
        if p[0] == t[0] or p[1] == t[1]:
            options.append([t])
        options += [[(p[0], t[1]), t], [(t[0], p[1]), t]]
        for x in sorted(range(self.grid.cols), key=lambda x: abs(x - t[1])):
            options.append([(p[0], x), (t[0], x), t])
        for y in sorted(range(self.grid.rows), key=lambda y: abs(y - t[0])):
            options.append([(y, p[1]), (y, t[1]), t])
        current = self.legs.get(q)
        for route in options:
            if route == current:
                continue
            path = [p, *route]
            if any(a == b for a, b in pairwise(path)):
                continue
            if all(self._free_waypoint(q, s) for s in route[:-1]) and (
                self.occ.get(route[0]) is None
            ):
                return route
        return None

    def _park(self, q: int) -> list[Site] | None:
        """Step q aside to any free site in its row or column."""
        p = self.pos[q]
        spots = [(p[0], c) for c in range(self.grid.cols)] + [
            (r, p[1]) for r in range(self.grid.rows)
        ]
        spots = [s for s in spots if s != p and self._free_waypoint(q, s)]
        if not spots:
            return None
        spots.sort(key=lambda s: abs(s[0] - p[0]) + abs(s[1] - p[1]))
        return [spots[0]]

    # -- step construction --

    def _ready(self, axis: str) -> dict[int, Site]:
        out = {}
        for q, legs in self.legs.items():
            if legs and leg_axis(self.pos[q], legs[0]) == axis:
                out[q] = legs[0]
        return out

    def _close(
        self, axis: str, ready: dict[int, Site], chosen: set[int]
    ) -> set[int] | None:
        """Smallest legal superset of ``chosen`` within ``ready``, or None."""
        grid, occ, pos = self.grid, self.occ, self.pos
        S = set(chosen)
        while True:
            f: dict[int, int] = {}
            lines: set[int] = set()
            for q in S:
                t0, t1 = _tone(axis, pos[q]), _tone(axis, ready[q])
                if f.setdefault(t0, t1) != t1:
                    return None
                lines.add(_line(axis, pos[q]))
            order = sorted(f.items())
            for (_, a), (_, b) in pairwise(order):
                if a >= b:
                    return None
            if grid.parity_split and (
                len({t % 2 for t in f}) > 1 or len({t % 2 for t in f.values()}) > 1
            ):
                return None
            if grid.max_tones is not None and (
                len(f) > grid.max_tones or len(lines) > grid.max_tones
            ):
                return None
            add: set[int] = set()
            for line in lines:
                for t0, t1 in f.items():
                    q = occ.get(_site(axis, line, t0))
                    if q is not None and q not in S:
                        if q in ready and _tone(axis, ready[q]) == t1:
                            add.add(q)
                        else:
                            return None
                    q = occ.get(_site(axis, line, t1))
                    lands = occ.get(_site(axis, line, t0)) is not None
                    if q is not None and q not in S and (grid.strict_dropoff or lands):
                        if q in ready:
                            add.add(q)  # must vacate; consistency rechecked
                        else:
                            return None
            if not add:
                return S
            S |= add

    def _step_candidates(self, axis: str, keep: int = 1) -> list[frozenset[int]]:
        """Distinct legal steps on ``axis``, largest first (at most ``keep``)."""
        ready = self._ready(axis)
        if not ready:
            return []
        qs = sorted(ready)
        pos = self.pos

        def disp(q: int) -> int:
            return _tone(axis, ready[q]) - _tone(axis, pos[q])

        found: set[frozenset[int]] = set()
        seeds = qs if self.seeds is None else qs[: self.seeds]
        for seed in seeds:
            d0, l0 = disp(seed), _line(axis, pos[seed])
            order = sorted(
                qs,
                key=lambda q: (
                    q != seed,
                    disp(q) != d0,
                    _line(axis, pos[q]) != l0,
                    abs(disp(q) - d0),
                    _tone(axis, pos[q]),
                ),
            )
            S: set[int] = set()
            for q in order:
                if q in S:
                    continue
                grown = self._close(axis, ready, S | {q})
                if grown is not None:
                    S = grown
            if S:
                found.add(frozenset(S))
            if keep == 1 and len(S) == len(ready):
                break
        return sorted(found, key=lambda f: (-len(f), sorted(f)))[:keep]

    def _best_step(self, axis: str) -> set[int]:
        cands = self._step_candidates(axis, 1)
        return set(cands[0]) if cands else set()

    # -- main loop --

    def _done(self, q: int) -> bool:
        return self.pos[q] == self.targets[q]

    def _resolve_deadlock(self) -> None:
        pending = [q for q in self.targets if not self._done(q)]

        # Prefer movers whose next waypoint is held by an atom that won't move
        # off it (a home atom, or a mover already on its target).
        def stuck_for_good(q: int) -> bool:
            legs = self.legs[q]
            if not legs:
                return True
            holder = self.occ.get(legs[0])
            return holder is None or holder not in self.targets or self._done(holder)

        pending.sort(key=lambda q: (not stuck_for_good(q), q))
        for q in pending:
            route = self._reroute(q)
            if route is not None:
                self.legs[q] = route
                return
        for q in pending:
            route = self._park(q)
            if route is not None:
                self.legs[q] = route
                return
        raise RoutingError("deadlock with no free site to park in")

    def _apply(self, axis: str, S: Iterable[int], steps: list[Step]) -> None:
        moves = tuple(sorted((q, self.pos[q], self.legs[q][0]) for q in S))
        steps.append(Step(axis, moves))
        apply_step(self.occ, moves)
        for q, _, dst in moves:
            self.pos[q] = dst
            self.legs[q].pop(0)

    def run(self, max_steps: int | None = None, pilot: int = 0) -> list[Step]:
        """Route to completion.

        ``pilot > 0`` scores up to ``pilot`` candidate steps per axis by
        finishing the layer greedily from each, and takes the best.
        """
        if max_steps is None:
            max_steps = 20 + 8 * len(self.targets)
        steps: list[Step] = []
        stalls = 0
        while True:
            for q in self.targets:
                if not self.legs[q] and not self._done(q):
                    self.legs[q] = self._reroute(q) or self._park(q) or []
            if all(self._done(q) for q in self.targets):
                return steps
            if len(steps) >= max_steps:
                raise RoutingError(f"no convergence in {max_steps} steps")
            cands = [
                (axis, S)
                for axis in ("H", "V")
                for S in self._step_candidates(axis, max(pilot, 1))
            ]
            if not cands:
                stalls += 1
                if stalls > 4 * len(self.targets) + 8:
                    raise RoutingError("stalled")
                self._resolve_deadlock()
                continue
            if pilot and len(cands) > 1:
                best_key, choice = None, cands[0]
                for axis, S in cands:
                    trial = self.clone()
                    tail: list[Step] = []
                    trial._apply(axis, S, tail)
                    try:
                        rest = len(trial.run(max_steps - len(steps) - 1))
                    except RoutingError:
                        continue
                    key = (rest, -len(S))
                    if best_key is None or key < best_key:
                        best_key, choice = key, (axis, S)
                axis, S = choice
            else:
                axis, S = max(cands, key=lambda a: len(a[1]))
            self._apply(axis, S, steps)


# --- mover selection ----------------------------------------------------------


def targets_for(
    home: dict[int, Site], layer: Sequence[tuple[int, int]], movers: Sequence[int]
) -> dict[int, Site]:
    """Mover joins its partner on the partner's pair site (odd column)."""
    out = {}
    for (a, b), m in zip(layer, movers):
        stay = b if m == a else a
        r, c = home[stay]
        out[m] = (r, c ^ 1)
    return out


def route_targets(
    grid: Grid,
    home: dict[int, Site],
    targets: dict[int, Site],
    routes: dict[int, list[Site]] | None = None,
    pilot: int = 0,
    **router_kw,
) -> list[Step]:
    router = LayerRouter(grid, home, targets, routes=routes, **router_kw)
    return router.run(pilot=pilot)


def count_steps(
    grid: Grid,
    home: dict[int, Site],
    layer: Sequence[tuple[int, int]],
    movers: Sequence[int],
    routes: dict[int, list[Site]] | None = None,
    pilot: int = 0,
    **router_kw,
) -> tuple[int, list[Step]]:
    targets = targets_for(home, layer, movers)
    steps = route_targets(grid, home, targets, routes, pilot, **router_kw)
    return len(steps), steps


MoverPolicy = Callable[[Grid, dict[int, Site], Sequence[tuple[int, int]]], list[int]]


def movers_control(grid, home, layer):
    return [a for a, _ in layer]


def movers_target(grid, home, layer):
    return [b for _, b in layer]


def route_templates(grid: Grid, home: dict[int, Site], src: Site, dst: Site):
    """Candidate waypoint lists from ``src`` (home) to ``dst`` (pair slot).

    ``None`` means "let the router pick" (its smart L-route). The rest are the
    two L-routes, an H-V-H detour through the odd column beside the source, and
    a V-H-V detour through each row that holds no home atom.
    """
    (rs, cs), (rt, ct) = src, dst
    occupied_rows = {r for r, _ in home.values()}
    out: list[list[Site] | None] = [None]
    if rs != rt:
        out += [[(rs, ct), dst], [(rt, cs), dst]]
        for x in (cs + 1, cs - 1):
            if 0 <= x < grid.cols and x != ct:
                out.append([(rs, x), (rt, x), dst])
    for y in range(grid.rows):
        if y not in occupied_rows and y not in (rs, rt):
            out.append([(y, cs), (y, ct), dst])
    return out


def disorder(home: dict[int, Site], targets: dict[int, Site]) -> int:
    """Crossing pairs among the movers' x-first legs: a smooth tie-breaker.

    Step counts plateau: freeing a row's horizontal leg to run as one step can
    take several mover flips, none of which saves a step alone. Counting the
    pairs that cannot share a step (crossing or merging tones in one row, or
    clashing row maps) gives the hill-climb a slope to follow.
    """
    by_row: dict[int, list[tuple[int, int]]] = {}
    vmoves: list[tuple[int, int]] = []
    for q, (rt, ct) in targets.items():
        r, c = home[q]
        if c != ct:
            by_row.setdefault(r, []).append((c, ct))
        if r != rt:
            vmoves.append((r, rt))
    bad = 0
    for legs in by_row.values():
        for i, (c1, d1) in enumerate(legs):
            for c2, d2 in legs[i + 1 :]:
                if (c1 - c2) * (d1 - d2) <= 0:
                    bad += 1
    for i, (a, b) in enumerate(vmoves):
        for c, d in vmoves[i + 1 :]:
            if (a - c) * (b - d) < 0 or (a == c) != (b == d):
                bad += 1
    return bad


def directional_picks(home: dict[int, Site]):
    """Uniform mover rules: control, target, left/right/up/down atom moves."""
    return (
        lambda a, b: a,
        lambda a, b: b,
        lambda a, b: min((a, b), key=lambda q: (home[q][1], home[q][0])),
        lambda a, b: max((a, b), key=lambda q: (home[q][1], home[q][0])),
        lambda a, b: min((a, b), key=lambda q: home[q]),
        lambda a, b: max((a, b), key=lambda q: home[q]),
    )


# One way to serve a pair: (qubit, target, route or None) for each atom moved.
Assignment = tuple[tuple[int, Site, "list[Site] | None"], ...]


def both_move_options(
    grid: Grid,
    home: dict[int, Site],
    a: int,
    b: int,
    blocked: set[Site],
    per_row: int = 1,
) -> list[Assignment]:
    """Ways for both atoms of a pair to move to a common CZ pair site.

    ``blocked`` holds home sites of atoms outside the layer, which never move.

    - Corner: one atom moves only vertically onto the even site in its own
      column and the other's row; the other moves only horizontally onto the
      odd site beside it. One leg each, so the two legs can sit in different,
      shared steps. When the two share a column, the corner is the horizontal
      mover's own home, which it vacates.
    - Same row: both slide horizontally to a free pair site in their row.
    - Cross row: one free pair site in each atom's row, nearest the midpoint.
    """
    (ra, ca), (rb, cb) = home[a], home[b]
    out: list[Assignment] = []
    if ra != rb:
        for h, v in ((a, b), (b, a)):
            (rh, _), (_, cv) = home[h], home[v]
            if (rh, cv) not in blocked:
                out.append(((v, (rh, cv), None), (h, (rh, cv + 1), None)))
    mid = (ca + cb) / 2
    for r in sorted({ra, rb}):
        evens = [
            c
            for c in range(0, grid.cols, 2)
            if (r, c) not in blocked
            and (r, c) not in (home[a], home[b])
            and not (r == ra and c == cb)
            and not (r == rb and c == ca)
        ]
        evens.sort(key=lambda c: (abs(c - mid), c))
        for c in evens[:per_row]:
            if ra == rb:
                left, right = (a, b) if ca < cb else (b, a)
                out.append(((left, (r, c), None), (right, (r, c + 1), None)))
            else:
                out.append(((a, (r, c), None), (b, (r, c + 1), None)))
                out.append(((b, (r, c), None), (a, (r, c + 1), None)))
    return out


def plan_local_search(
    grid: Grid,
    home: dict[int, Site],
    layer: Sequence[tuple[int, int]],
    *,
    rounds: int = 4,
    templates: bool = True,
    both: bool = False,
) -> tuple[dict[int, Site], dict[int, list[Site]]]:
    """Hill-climb over how each pair is served, scored by the greedy router.

    Per pair: which atom moves and its route, or (``both``) both atoms moving
    to a common pair site. Returns ``(targets, routes)``.
    """
    participants = {q for p in layer for q in p}
    blocked = {s for q, s in home.items() if q not in participants}
    DIRECTIONAL_PICKS = directional_picks(home)
    options: list[list[Assignment]] = []
    for a, b in layer:
        opts: list[Assignment] = []
        for m, stay in ((a, b), (b, a)):
            r, c = home[stay]
            t = (r, c ^ 1)
            for tm in route_templates(grid, home, home[m], t) if templates else [None]:
                opts.append(((m, t, tm),))
        if both:
            opts += both_move_options(grid, home, a, b, blocked)
        options.append(opts)
    gates = {frozenset(p) for p in layer}

    def build(choice: Sequence[int]):
        targets: dict[int, Site] = {}
        routes: dict[int, list[Site]] = {}
        for i, k in enumerate(choice):
            for q, t, route in options[i][k]:
                targets[q] = t
                if route is not None:
                    routes[q] = route
        return targets, routes

    def valid(targets: dict[int, Site]) -> bool:
        final = {s: q for q, s in home.items() if q not in targets}
        for q, t in targets.items():
            if t in final:
                return False  # two movers, or a mover onto a parked atom
            final[t] = q
        for s, q in final.items():
            o = final.get((s[0], s[1] ^ 1))
            if o is not None and frozenset((q, o)) not in gates:
                return False  # stray CZ pair
        return True

    def score(choice: Sequence[int]):
        targets, routes = build(choice)
        if not valid(targets):
            return (10**9, 0, 0)
        try:
            steps = route_targets(grid, home, targets, routes)
        except RoutingError:
            return (10**9, 0, 0)
        return (len(steps), disorder(home, targets), sum(len(s.moves) for s in steps))

    # Start from the best uniform rule (smart routes): controls move, targets
    # move, or every pair moving the same way. A uniform direction keeps
    # interleaved pairs in order and identical rows identical, which single
    # flips cannot reach from a mixed start: each flip alone costs a step.
    def first(m: int, opts: list[Assignment]) -> int:
        return next(
            k
            for k, o in enumerate(opts)
            if len(o) == 1 and o[0][0] == m and o[0][2] is None
        )

    starts = [
        [first(pick(a, b), opts) for opts, (a, b) in zip(options, layer)]
        for pick in DIRECTIONAL_PICKS
    ]
    best = min(starts, key=score)
    best_score = score(best)
    for _ in range(rounds):
        improved = False
        for i, opts in enumerate(options):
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
    return build(best)


def movers_local_search(grid, home, layer, *, rounds: int = 3, **router_kw):
    """Hill-climb over which atom of each pair moves (smart routes only)."""
    targets, _ = plan_local_search(grid, home, layer, rounds=rounds, templates=False)
    return [a if a in targets else b for a, b in layer]


# --- independent checker -----------------------------------------------------


def check_layer(
    grid: Grid,
    home: dict[int, Site],
    layer: Sequence[tuple[int, int]],
    forward: Sequence[Step],
) -> None:
    """Replay forward then reversed steps; raise AssertionError on any fault."""
    occ = {s: q for q, s in home.items()}
    for i, step in enumerate(forward):
        why = step_violation(grid, occ, step.axis, step.moves)
        assert why is None, f"forward step {i}: {why}"
        apply_step(occ, step.moves)
    pos = {q: s for s, q in occ.items()}
    gate = {frozenset(p) for p in layer}
    for a, b in layer:
        (ra, ca), (rb, cb) = pos[a], pos[b]
        assert ra == rb and ca // 2 == cb // 2 and ca != cb, f"pair {a},{b} apart"
    for s, q in occ.items():
        other = occ.get((s[0], s[1] ^ 1))
        if other is not None:
            assert frozenset((q, other)) in gate, f"stray CZ pair q{q},q{other}"
    for i, step in enumerate(reversed(forward)):
        back = reverse_step(step)
        why = step_violation(grid, occ, back.axis, back.moves)
        assert why is None, f"return step {i}: {why}"
        apply_step(occ, back.moves)
    assert occ == {s: q for q, s in home.items()}, "not back home"
