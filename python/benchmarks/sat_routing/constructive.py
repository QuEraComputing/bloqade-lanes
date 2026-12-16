"""Constructive routers for the hypercube (H) and shift (S) grid families.

Both families give every atom a set of moves that can happen in any order:

* **H**: one bit flip, in a fixed direction, for each row or column bit where
  the atom differs from its target (the needed flips of
  :func:`families.hypercube_bus_bound`);
* **S**: one shift by ``2^k`` for each set bit ``k`` of the column
  displacement ``|dx|`` (right if ``dx > 0``), and likewise for rows. Partial
  sums of same-signed powers of two stay inside the grid, in any order.

:func:`route` sweeps the bus groups in a fixed order. At each group it packs
the atoms that need it, and whose destinations are free (or vacated in the
same shot), into valid rectangles, one shot each, until none is left. When a
full sweep moves nothing (atoms blocking each other), one blocker is moved to
a free site and its needs are recomputed. Several sweep orders are tried and
the shortest plan kept. Polynomial time; plans are replayed by the caller.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import BusGroup, RoutingInstance, RoutingModel


@dataclass(frozen=True)
class ConstructivePlan:
    shots: tuple[tuple[int, ...], ...]
    """Lane indices of each shot."""
    detours: int
    """Moves made only to break a deadlock."""
    order: str


def _group_index(model: RoutingModel) -> dict[tuple[int, int, int], int]:
    """``(move_type, bus_id, direction) -> group index`` (single zone)."""
    return {(g.key[0], g.key[2], g.key[3]): g.index for g in model.groups}


def _needs(
    family: str,
    rows: int,
    cols: int,
    here: int,
    goal: int,
    index: dict[tuple[int, int, int], int],
) -> list[int]:
    """The group indices an atom at ``here`` needs to reach ``goal``."""
    r0, c0, r1, c1 = here % rows, here // rows, goal % rows, goal // rows
    out: list[int] = []
    if family == "H":
        for b in range(rows.bit_length() - 1):
            if (r0 >> b) & 1 != (r1 >> b) & 1:
                out.append(index[0, b, 0 if (r1 >> b) & 1 else 1])  # site bus
        for b in range(cols.bit_length() - 1):
            if (c0 >> b) & 1 != (c1 >> b) & 1:
                out.append(index[1, b, 0 if (c1 >> b) & 1 else 1])  # word bus
        return out
    for move_type, delta in ((1, c1 - c0), (0, r1 - r0)):
        direction = 0 if delta > 0 else 1
        k = 0
        mag = abs(delta)
        while mag:
            if mag & 1:
                out.append(index[move_type, (1 << k) - 1, direction])  # shift 2^k
            mag >>= 1
            k += 1
    return out


class _Router:
    def __init__(self, inst: RoutingInstance, family: str, rows: int, cols: int):
        self.inst, self.model = inst, inst.model
        self.family, self.rows, self.cols = family, rows, cols
        self.index = _group_index(self.model)
        self.pos: dict[int, int] = dict(inst.initial)
        self.occ: dict[int, int] = {v: q for q, v in self.pos.items()}
        self.need: dict[int, list[int]] = {
            q: _needs(family, rows, cols, self.pos[q], inst.target[q], self.index)
            for q in inst.target
        }
        self.shots: list[tuple[int, ...]] = []
        self.detours = 0

    # ── one shot ─────────────────────────────────────────────────

    def _free_rider(self, q: int, dst: int, later: set[int]) -> bool:
        """Sweeping ``q`` to ``dst`` costs no shot: its new needs all come later."""
        if q not in self.need:
            return False
        after = _needs(
            self.family, self.rows, self.cols, dst, self.inst.target[q], self.index
        )
        return all(g in later for g in after)

    def _rectangle(
        self, group: BusGroup, movers: set[int], later: set[int]
    ) -> list[int] | None:
        """A valid rectangle of ``group`` holding many of ``movers`` (atoms).

        An atom that does not want this group may be swept along when its
        repair needs only groups still to come in this sweep (``later``)."""
        model, blocked = self.model, self.inst.blocked
        nx, ny = len(group.xs), len(group.ys)
        valid = np.zeros((nx, ny), dtype=bool)
        mover = np.zeros((nx, ny), dtype=bool)
        rider = np.zeros((nx, ny), dtype=bool)
        sweeping: set[int] = set(movers)
        for (i, j), li in group.cell_lane.items():
            lane = model.lanes[li]
            here = self.occ.get(lane.src)
            if (
                here is not None
                and here not in movers
                and self._free_rider(here, lane.dst, later)
            ):
                sweeping.add(here)
        for (i, j), li in group.cell_lane.items():
            lane = model.lanes[li]
            if lane.src in blocked or lane.dst in blocked:
                continue
            here = self.occ.get(lane.src)
            if here is not None and here not in sweeping:
                continue  # would sweep up an atom it cannot afford to
            there = self.occ.get(lane.dst)
            if there is not None and there not in sweeping:
                continue  # would land on an atom that stays
            valid[i, j] = True
            mover[i, j] = here is not None and here in movers
            rider[i, j] = here is not None and here not in movers
        if not mover.any():
            return None
        best: tuple[int, Any, Any] | None = None
        seeds = [("row", j) for j in range(ny) if mover[:, j].any()] + [
            ("col", i) for i in range(nx) if mover[i, :].any()
        ]
        for axis, k in seeds:
            if axis == "row":
                xs = mover[:, k].copy()
                ys = valid[xs, :].all(axis=0)
            else:
                ys = mover[k, :].copy()
                xs = valid[:, ys].all(axis=1)
            for _ in range(4):  # alternate until stable
                xs = valid[:, ys].all(axis=1) & mover[:, ys].any(axis=1)
                ys = valid[xs, :].all(axis=0) & mover[xs, :].any(axis=0)
            block = np.ix_(xs, ys)
            gain = int(mover[block].sum())
            score = 4 * gain - int(rider[block].sum())
            if gain and (best is None or score > best[0]):
                best = (score, xs, ys)
        if best is None:
            return None
        _, xs, ys = best
        cells = {
            (int(i), int(j)) for i in np.flatnonzero(xs) for j in np.flatnonzero(ys)
        }
        # Conveyor check: an occupied destination must be vacated by a cell of
        # this rectangle; drop columns until it is.
        while cells:
            srcs = {model.lanes[group.cell_lane[c]].src for c in cells}
            bad = {
                c[0]
                for c in cells
                if model.lanes[group.cell_lane[c]].dst in self.occ
                and model.lanes[group.cell_lane[c]].dst not in srcs
            }
            if not bad:
                break
            cells = {c for c in cells if c[0] not in bad}
        if not any(
            self.occ.get(model.lanes[group.cell_lane[c]].src) in movers for c in cells
        ):
            return None
        return [group.cell_lane[c] for c in sorted(cells)]

    def _apply(self, lanes: list[int], useful: bool) -> None:
        model = self.model
        moves = []
        for li in lanes:
            lane = model.lanes[li]
            q = self.occ.get(lane.src)
            if q is not None:
                moves.append((q, lane.src, lane.dst, lane.group))
        for q, src, _, _ in moves:
            del self.occ[src]
        for q, _, dst, g in moves:
            self.occ[dst] = q
            self.pos[q] = dst
            if q in self.need:
                if useful and g in self.need[q]:
                    self.need[q].remove(g)
                else:
                    self.need[q] = _needs(
                        self.family,
                        self.rows,
                        self.cols,
                        dst,
                        self.inst.target[q],
                        self.index,
                    )
        self.shots.append(tuple(lanes))

    # ── sweeps ───────────────────────────────────────────────────

    def _sweep(self, order: list[int]) -> bool:
        needed = {g for needs in self.need.values() for g in needs}
        order = order + sorted(needed - set(order))  # groups needed after detours
        progress = False
        for pos, g in enumerate(order):
            group = self.model.groups[g]
            later = set(order[pos + 1 :])
            while True:
                movers = {
                    q
                    for q, needs in self.need.items()
                    if g in needs and self.pos[q] in group.lane_from
                }
                if not movers:
                    break
                lanes = self._rectangle(group, movers, later)
                if lanes is None:
                    break
                self._apply(lanes, useful=True)
                progress = True
        return progress

    def _break_deadlock(self, rng: random.Random) -> bool:
        """Move one atom that blocks a needed move to a free site."""
        model = self.model
        stuck = [q for q, needs in self.need.items() if needs]
        rng.shuffle(stuck)
        for q in stuck:
            for g in self.need[q]:
                li = model.groups[g].lane_from.get(self.pos[q])
                if li is None:
                    continue
                blocker = self.occ.get(model.lanes[li].dst)
                if blocker is None:
                    continue
                exits = [
                    lane
                    for lane in (
                        model.lanes[x] for x in model.out_lanes[self.pos[blocker]]
                    )
                    if lane.dst not in self.occ and lane.dst not in self.inst.blocked
                ]
                if exits:
                    lane = rng.choice(exits)
                    self._apply([lane.index], useful=False)
                    self.detours += 1
                    return True
        return False

    def run(self, order: list[int], seed: int, max_rounds: int) -> bool:
        rng = random.Random(seed)
        for _ in range(max_rounds):
            if not any(self.need.values()):
                return True
            if not self._sweep(order) and not self._break_deadlock(rng):
                return False
        return not any(self.need.values())


def _orders(
    model: RoutingModel,
    inst: RoutingInstance,
    family: str,
    rows: int,
    cols: int,
    tries: int,
    seed: int,
) -> list[tuple[str, list[int]]]:
    index = _group_index(model)
    counts: dict[int, int] = {}
    for q, goal in inst.target.items():
        for g in _needs(family, rows, cols, inst.initial[q], goal, index):
            counts[g] = counts.get(g, 0) + 1
    used = sorted(counts)
    orders = [
        ("most_needed_first", sorted(used, key=lambda g: -counts[g])),
        ("least_needed_first", sorted(used, key=lambda g: counts[g])),
        ("by_bus", used),
        ("by_bus_reversed", used[::-1]),
    ]
    rng = random.Random(seed)
    for t in range(tries):
        shuffled = used[:]
        rng.shuffle(shuffled)
        orders.append((f"random_{t}", shuffled))
    return orders


def route(
    inst: RoutingInstance,
    family: str,
    rows: int,
    cols: int,
    tries: int = 4,
    seed: int = 0,
    max_rounds: int = 400,
) -> ConstructivePlan | None:
    """Shortest constructive plan over several sweep orders; ``None`` if all fail."""
    if family not in ("H", "S"):
        raise ValueError("family must be 'H' or 'S'")
    if set(inst.target) != set(inst.initial):
        raise ValueError("every atom needs a fixed target")
    best: ConstructivePlan | None = None
    for name, order in _orders(inst.model, inst, family, rows, cols, tries, seed):
        router = _Router(inst, family, rows, cols)
        if router.run(order, seed, max_rounds) and (
            best is None or len(router.shots) < len(best.shots)
        ):
            best = ConstructivePlan(tuple(router.shots), router.detours, name)
    return best


def shift_counting_bound(inst: RoutingInstance, rows: int) -> int:
    """Lower bound on family S from counting subsequence sums.

    With ``k`` horizontal shots, atoms can realise at most ``2^k`` distinct
    column displacements (one per subset of those shots), and likewise for
    rows; every shot is one axis. So ``T* >= ceil(log2 #dx) + ceil(log2 #dy)``,
    counting a zero displacement when it occurs.
    """
    dxs = {inst.target[q] // rows - inst.initial[q] // rows for q in inst.target}
    dys = {inst.target[q] % rows - inst.initial[q] % rows for q in inst.target}
    return math.ceil(math.log2(len(dxs))) + math.ceil(math.log2(len(dys)))


# ── schedule-driven routing ─────────────────────────────────────────


def binary_shift_schedule(
    model: RoutingModel,
    rows: int,
    cols: int,
    descending: bool = True,
    rows_first: bool = False,
) -> list[int]:
    """Family S: shifts by every power of two, both signs, both axes.

    Every displacement is a subsequence sum of it (a binary expansion, in
    any order of the powers), so every atom can follow it.
    """
    index = _group_index(model)
    axes = [(0, rows), (1, cols)] if rows_first else [(1, cols), (0, rows)]
    out: list[int] = []
    powers = max(rows, cols).bit_length()
    ks = range(powers - 1, -1, -1) if descending else range(powers)
    for k in ks:
        for move_type, size in axes:
            if (1 << k) < size:
                for direction in (0, 1):
                    out.append(index[move_type, (1 << k) - 1, direction])
    return out


class _ScheduledRouter(_Router):
    """Follow a fixed schedule of bus groups; atoms choose which steps to take."""

    def _good(self, schedule: list[int], q: int, start: int) -> list[set[int]]:
        """``good[i]``: locations from which ``q``'s target is reachable using
        ``schedule[start + i:]`` (at most one lane per step)."""
        model, blocked = self.model, self.inst.blocked
        steps = schedule[start:]
        good: list[set[int]] = [set() for _ in range(len(steps) + 1)]
        good[-1] = {self.inst.target[q]}
        for i in range(len(steps) - 1, -1, -1):
            g = steps[i]
            nxt = good[i + 1]
            cur = set(nxt)
            for v in nxt:
                for li in model.in_lanes[v]:
                    lane = model.lanes[li]
                    if lane.group == g and lane.src not in blocked:
                        cur.add(lane.src)
            good[i] = cur
        return good

    def run_schedule(self, schedule: list[int]) -> set[int]:
        """Run one schedule; return the atoms that did not reach their target."""
        model = self.model
        todo = [q for q in self.inst.target if self.pos[q] != self.inst.target[q]]
        good = {q: self._good(schedule, q, 0) for q in todo}
        for i, g in enumerate(schedule):
            group = model.groups[g]
            while True:
                must: set[int] = set()
                may: set[int] = set()
                for q in todo:
                    v = self.pos[q]
                    li = group.lane_from.get(v)
                    if li is None:
                        continue
                    take = model.lanes[li].dst in good[q][i + 1]
                    skip = v in good[q][i + 1]
                    if take and not skip:
                        must.add(q)
                    elif take:
                        may.add(q)
                if not must:
                    break
                lanes = self._rectangle_scheduled(group, must, may)
                if lanes is None:
                    break
                self._apply(lanes, useful=False)
        return {q for q in self.inst.target if self.pos[q] != self.inst.target[q]}

    def _rectangle_scheduled(
        self, group: BusGroup, must: set[int], may: set[int]
    ) -> list[int] | None:
        model, blocked = self.model, self.inst.blocked
        nx, ny = len(group.xs), len(group.ys)
        valid = np.zeros((nx, ny), dtype=bool)
        weight = np.zeros((nx, ny), dtype=np.int64)
        moving = must | may
        for (i, j), li in group.cell_lane.items():
            lane = model.lanes[li]
            if lane.src in blocked or lane.dst in blocked:
                continue
            here = self.occ.get(lane.src)
            if here is not None and here not in moving:
                continue
            there = self.occ.get(lane.dst)
            if there is not None and there not in moving:
                continue
            valid[i, j] = True
            if here in must:
                weight[i, j] = 1
        if not weight.any():
            return None
        has = weight > 0
        best: tuple[int, Any, Any] | None = None
        seeds = [("row", j) for j in range(ny) if has[:, j].any()] + [
            ("col", i) for i in range(nx) if has[i, :].any()
        ]
        for axis, k in seeds:
            if axis == "row":
                xs = has[:, k].copy()
                ys = valid[xs, :].all(axis=0)
            else:
                ys = has[k, :].copy()
                xs = valid[:, ys].all(axis=1)
            for _ in range(4):
                xs = valid[:, ys].all(axis=1) & has[:, ys].any(axis=1)
                ys = valid[xs, :].all(axis=0) & has[xs, :].any(axis=0)
            score = int(weight[np.ix_(xs, ys)].sum())
            if score and (best is None or score > best[0]):
                best = (score, xs, ys)
        if best is None:
            return None
        _, xs, ys = best
        cells = {
            (int(i), int(j)) for i in np.flatnonzero(xs) for j in np.flatnonzero(ys)
        }
        while cells:
            srcs = {model.lanes[group.cell_lane[c]].src for c in cells}
            bad = {
                c[0]
                for c in cells
                if model.lanes[group.cell_lane[c]].dst in self.occ
                and model.lanes[group.cell_lane[c]].dst not in srcs
            }
            if not bad:
                break
            cells = {c for c in cells if c[0] not in bad}
        if not any(
            self.occ.get(model.lanes[group.cell_lane[c]].src) in must for c in cells
        ):
            return None
        return [group.cell_lane[c] for c in sorted(cells)]


def route_scheduled(
    inst: RoutingInstance,
    family: str,
    rows: int,
    cols: int,
    schedules: list[tuple[str, list[int]]],
    max_passes: int = 30,
    seed: int = 0,
) -> ConstructivePlan | None:
    """Best plan over ``schedules``: follow one, then repair stragglers with the
    family's own needs (one more schedule per pass) until all arrive."""
    best: ConstructivePlan | None = None
    rng = random.Random(seed)
    for name, schedule in schedules:
        router = _ScheduledRouter(inst, family, rows, cols)
        left = router.run_schedule(schedule)
        for _ in range(max_passes):
            if not left:
                break
            for q in list(router.need):
                router.need[q] = _needs(
                    family, rows, cols, router.pos[q], inst.target[q], router.index
                )
            repair = sorted({g for q in left for g in router.need[q]})
            before = len(router.shots)
            left = router.run_schedule(repair) if repair else left
            if len(router.shots) == before and left and not router._break_deadlock(rng):
                break
        if not left and (best is None or len(router.shots) < len(best.shots)):
            best = ConstructivePlan(tuple(router.shots), router.detours, name)
    return best


def family_schedules(
    inst: RoutingInstance,
    family: str,
    rows: int,
    cols: int,
    tries: int = 6,
    seed: int = 0,
) -> list[tuple[str, list[int]]]:
    """Candidate schedules: needed flips in several orders (H), or binary
    shift schedules in both orders and axis interleavings (S)."""
    model = inst.model
    if family == "S":
        return [
            (
                f"binary_{'desc' if d else 'asc'}_{'rows' if r else 'cols'}_first",
                binary_shift_schedule(model, rows, cols, descending=d, rows_first=r),
            )
            for d in (True, False)
            for r in (False, True)
        ]
    return _orders(model, inst, family, rows, cols, tries, seed)
