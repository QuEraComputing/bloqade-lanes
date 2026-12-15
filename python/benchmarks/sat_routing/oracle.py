"""Brute-force reference optimum, for checking the SAT encoding on tiny instances.

Breadth-first search over configurations, where the successors of a
configuration are produced by trying candidate lane groups and letting the
Rust validator decide. It shares no constraint logic with the encoding:

* candidate shots are every product of a non-empty column subset and a
  non-empty row subset of a bus group (any group ``check_lanes`` accepts is
  such a product, by the complete-grid rule; :func:`accepted_lane_subsets`
  re-checks that claim by power set on small groups);
* a candidate is kept iff ``ArchSpec.check_lanes`` accepts it statically and
  ``AtomStateData.validate_moves`` accepts it against the configuration with
  phantom atoms on blocked sites, plus the search-model rules B1-B3.

The BFS depth of the first goal configuration is the true minimum number of
shots under the validator's rules.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, combinations

from bloqade.lanes.bytecode._native import AtomStateData, LaneAddress
from bloqade.lanes.bytecode.exceptions import MoveValidationError

from .model import BusGroup, RoutingInstance, RoutingModel


def _nonempty_subsets(n: int) -> Iterator[tuple[int, ...]]:
    return chain.from_iterable(combinations(range(n), r) for r in range(1, n + 1))


@dataclass(frozen=True)
class Rectangle:
    group: int
    lanes: tuple[LaneAddress, ...]
    srcs: frozenset[int]


def static_rectangles(model: RoutingModel, group: BusGroup) -> list[Rectangle]:
    """Every column x row product of ``group`` that ``check_lanes`` accepts."""
    out: list[Rectangle] = []
    for cols in _nonempty_subsets(len(group.xs)):
        if model.capacity is not None and len(cols) > model.capacity[0]:
            continue
        for rows in _nonempty_subsets(len(group.ys)):
            if model.capacity is not None and len(rows) > model.capacity[1]:
                continue
            cells = [(i, j) for i in cols for j in rows]
            if any(c not in group.cell_lane for c in cells):
                continue
            lanes = [model.lanes[group.cell_lane[c]] for c in cells]
            addrs = [lane.address for lane in lanes]
            if model.arch.check_lanes(addrs):
                continue
            out.append(
                Rectangle(
                    group.index, tuple(addrs), frozenset(lane.src for lane in lanes)
                )
            )
    return out


def accepted_lane_subsets(model: RoutingModel, group: BusGroup) -> set[frozenset[int]]:
    """Every non-empty lane subset of ``group`` that ``check_lanes`` accepts.

    Power set, so only for small groups; used to confirm that the accepted
    subsets are exactly the rectangles :func:`static_rectangles` enumerates.
    """
    lanes = list(group.lanes)
    assert len(lanes) <= 14, "power set too large"
    accepted: set[frozenset[int]] = set()
    for subset in _nonempty_subsets(len(lanes)):
        chosen = [lanes[i] for i in subset]
        if not model.arch.check_lanes([model.lanes[li].address for li in chosen]):
            accepted.add(frozenset(chosen))
    return accepted


@dataclass(frozen=True)
class OracleResult:
    optimum: int | None
    """``None`` if no goal was found within the limits."""
    states_expanded: int
    states_seen: int
    mean_branching: float
    """Mean number of distinct child configurations per expanded state."""
    complete: bool
    """Whether the search ran to the goal or exhausted the space."""


def bfs_optimum(
    instance: RoutingInstance, max_depth: int = 20, max_states: int = 200_000
) -> OracleResult:
    model = instance.model
    arch = model.arch
    qubits = instance.qubits
    rects = [
        r
        for g in model.groups
        for r in static_rectangles(model, g)
        if not (r.srcs & instance.blocked)  # B1
    ]
    phantom_base = max(qubits, default=-1) + 1
    phantoms = {
        phantom_base + i: model.locations[v]
        for i, v in enumerate(sorted(instance.blocked))
    }

    def is_goal(config: tuple[int, ...]) -> bool:
        return instance.goal_reached(dict(zip(qubits, config)))

    # With lookahead the state also records whether the current layer's CZ has
    # happened. Firing it is free and allowed wherever that layer is placed.
    lookahead = bool(instance.next_pairs)

    def lift(config: tuple[int, ...], done: bool) -> list[tuple[tuple[int, ...], bool]]:
        out = [(config, done)]
        if (
            lookahead
            and not done
            and instance.layer_reached(instance.pairs, dict(zip(qubits, config)))
        ):
            out.append((config, True))
        return out

    def finished(node: tuple[tuple[int, ...], bool]) -> bool:
        config, done = node
        return (done or not lookahead) and is_goal(config)

    start = tuple(instance.initial[q] for q in qubits)
    layer = lift(start, False)
    if any(finished(node) for node in layer):
        return OracleResult(0, 0, 1, 0.0, True)
    seen = set(layer)
    expanded = 0
    children_total = 0
    for depth in range(1, max_depth + 1):
        nxt: list[tuple[tuple[int, ...], bool]] = []
        for config, done in layer:
            expanded += 1
            occupied = set(config)
            state = AtomStateData.from_qubit_locations(
                {**{q: model.locations[v] for q, v in zip(qubits, config)}, **phantoms}
            )
            children: set[tuple[int, ...]] = set()
            for rect in rects:
                if not (rect.srcs & occupied):  # B2
                    continue
                try:
                    token = state.validate_moves(list(rect.lanes), arch)
                except MoveValidationError:
                    continue  # the validator's verdict: not executable here
                after = state.apply_validated(token).qubit_to_locations
                children.add(tuple(model.index_of(after[q]) for q in qubits))
            children_total += len(children)
            for child in children:
                for node in lift(child, done):
                    if node in seen:
                        continue
                    if finished(node):
                        return OracleResult(
                            depth,
                            expanded,
                            len(seen) + 1,
                            children_total / expanded,
                            True,
                        )
                    seen.add(node)
                    nxt.append(node)
                    if len(seen) >= max_states:
                        return OracleResult(
                            None, expanded, len(seen), children_total / expanded, False
                        )
        if not nxt:
            return OracleResult(
                None, expanded, len(seen), children_total / expanded, True
            )
        layer = nxt
    return OracleResult(
        None, expanded, len(seen), children_total / max(expanded, 1), False
    )
