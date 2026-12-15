"""The finite routing model an ``ArchSpec`` induces, as the SAT encoding sees it.

The model is read off the native ``ArchSpec`` through the same queries the
validator uses (``lane_endpoints``, ``location_position``), so the encoding
inherits the validator's notion of a lane rather than re-deriving it:

* **Locations** ``V``: every ``(zone, word, site)`` of the spec.
* **Lanes** ``Λ``: every valid lane address, both directions. A lane is a
  directed edge ``src → dst`` between locations, where ``src`` is where an
  atom *leaves from* (for a backward lane that is the bus's forward
  destination).
* **Bus groups** ``K``: the lanes sharing ``(move_type, zone_id, bus_id,
  direction)``. A shot draws all its lanes from one group (rule S3).
* **Cells**: each lane of a group sits at its source's physical position. The
  group's distinct source x values are its *columns*, its distinct source y
  values its *rows*, and a lane is the cell ``(column, row)``. A shot is a
  rectangle ``X' × Y'`` of columns and rows every cell of which holds a lane
  (rule S5).

Two properties of a group make "a shot is a rectangle of cells" exact, and
they are checked here rather than assumed (the exhaustive generator checks
the same two, as P1 and P2):

* **P1**: no two lane sources of a group share a position, so a cell holds at
  most one lane.
* **P2**: the source → destination position map is *separable*: lanes in one
  source column share a destination column, and lanes in one source row share
  a destination row. A source rectangle ``X' × Y'`` then lands on
  ``f_x(X') × f_y(Y')``, which is again a complete grid, so the validator's
  destination-side grid check holds automatically.

Destinations within a group are also checked distinct (D3), which a validated
spec guarantees.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from bloqade.lanes.bytecode._native import (
    ArchSpec,
    Direction,
    LaneAddress,
    LocationAddress,
    MoveType,
)

GroupKey = tuple[int, int, int, int]
"""``(move_type, zone_id, bus_id, direction)`` as integers."""


class PreconditionError(ValueError):
    """The spec violates P1, P2 or D3, so a shot is not a rectangle of cells."""


@dataclass(frozen=True)
class Lane:
    """One directed lane of the spec.

    ``src`` and ``dst`` are location indices into
    :attr:`RoutingModel.locations`: the atom leaves ``src`` and lands on
    ``dst``. ``col`` and ``row`` index the lane's cell on its group's source
    grid.
    """

    index: int
    address: LaneAddress
    src: int
    dst: int
    group: int
    col: int
    row: int


@dataclass(frozen=True)
class BusGroup:
    """The lanes one AOD shot may draw from, laid out on their source grid."""

    index: int
    key: GroupKey
    xs: tuple[float, ...]
    """Source columns: the distinct physical x of the group's lane sources."""
    ys: tuple[float, ...]
    """Source rows: the distinct physical y of the group's lane sources."""
    lanes: tuple[int, ...]
    cell_lane: Mapping[tuple[int, int], int]
    """``(col, row) -> lane index``. A cell absent here is a hole."""
    lane_from: Mapping[int, int]
    """``src location -> lane index`` within the group (a bus is a function)."""

    @property
    def label(self) -> str:
        move_type, zone_id, bus_id, direction = self.key
        mt = {0: "site", 1: "word", 2: "zone"}[move_type]
        d = "fwd" if direction == 0 else "bwd"
        return f"z{zone_id}:{mt}{bus_id}:{d}"


def _candidate_lanes(arch: ArchSpec) -> Iterable[LaneAddress]:
    """Every lane address the spec's buses define, both directions.

    Mirrors ``bloqade.lanes.arch.spec.ArchSpec.iter_all_lanes``; candidates
    the spec does not resolve are dropped by the caller.
    """
    directions = (Direction.FORWARD, Direction.BACKWARD)
    for zone_id, zone in enumerate(arch.zones):
        for bus_id, bus in enumerate(zone.site_buses):
            for word_id in zone.words_with_site_buses:
                for site_id in bus.src:
                    for d in directions:
                        yield LaneAddress(
                            MoveType.SITE, zone_id, word_id, site_id, bus_id, d
                        )
        for bus_id, wbus in enumerate(zone.word_buses):
            for site_id, _ in zone.word_bus_site_pairs(bus_id):
                for word_id in wbus.src:
                    for d in directions:
                        yield LaneAddress(
                            MoveType.WORD, zone_id, word_id, site_id, bus_id, d
                        )
    for bus_id, zbus in enumerate(arch.zone_buses):
        for src_zone, src_word in zbus.src:
            for site_id in range(arch.sites_per_word):
                for d in directions:
                    yield LaneAddress(
                        MoveType.ZONE, src_zone, src_word, site_id, bus_id, d
                    )


@dataclass(frozen=True)
class RoutingModel:
    """Locations, lanes and bus groups of one architecture."""

    arch: ArchSpec
    locations: tuple[LocationAddress, ...]
    location_index: Mapping[int, int]
    """Encoded ``LocationAddress`` -> index into :attr:`locations`."""
    positions: tuple[tuple[float, float], ...]
    lanes: tuple[Lane, ...]
    groups: tuple[BusGroup, ...]
    capacity: tuple[int, int] | None
    """AOD tone limit ``(columns, rows)`` per shot; ``None`` is unlimited."""
    out_lanes: tuple[tuple[int, ...], ...] = field(repr=False)
    in_lanes: tuple[tuple[int, ...], ...] = field(repr=False)
    slots: tuple[tuple[int, int], ...] = field(default=(), repr=False)
    """Entangling slots: for every entangling word pair ``(w_a, w_b)`` of a zone
    and every site ``s``, the locations ``(zone, w_a, s)`` and ``(zone, w_b, s)``.
    A CZ pair is placed when its two atoms fill one slot, in either order."""
    partner_of: Mapping[int, int] = field(default_factory=dict, repr=False)
    """Location -> the other location of its slot."""

    @classmethod
    def from_arch(
        cls, arch: ArchSpec, capacity: tuple[int, int] | None = None
    ) -> RoutingModel:
        """Build the model; ``capacity`` overrides the spec's ``aod_capacity``."""
        locations: list[LocationAddress] = []
        positions: list[tuple[float, float]] = []
        for zone_id in range(len(arch.zones)):
            for word_id in range(len(arch.words)):
                for site_id in range(arch.sites_per_word):
                    loc = LocationAddress(zone_id, word_id, site_id)
                    pos = arch.location_position(loc)
                    assert pos is not None, loc
                    locations.append(loc)
                    positions.append(pos)
        location_index = {loc.encode(): i for i, loc in enumerate(locations)}

        # Resolve and de-duplicate lanes, then bucket them by group.
        seen: set[int] = set()
        by_group: dict[GroupKey, list[tuple[LaneAddress, int, int]]] = {}
        for addr in _candidate_lanes(arch):
            enc = addr.encode()
            if enc in seen:
                continue
            seen.add(enc)
            ends = arch.lane_endpoints(addr)
            if ends is None:
                continue
            src, dst = ends
            key: GroupKey = (
                int(addr.move_type),
                addr.zone_id,
                addr.bus_id,
                int(addr.direction),
            )
            by_group.setdefault(key, []).append(
                (addr, location_index[src.encode()], location_index[dst.encode()])
            )

        lanes: list[Lane] = []
        groups: list[BusGroup] = []
        for key in sorted(by_group):
            members = by_group[key]
            k = len(groups)
            xs = tuple(sorted({positions[s][0] for _, s, _ in members}))
            ys = tuple(sorted({positions[s][1] for _, s, _ in members}))
            col_of = {x: i for i, x in enumerate(xs)}
            row_of = {y: j for j, y in enumerate(ys)}
            cell_lane: dict[tuple[int, int], int] = {}
            lane_from: dict[int, int] = {}
            dsts: set[int] = set()
            dst_col: dict[int, float] = {}
            dst_row: dict[int, float] = {}
            idxs: list[int] = []
            for addr, s, d in sorted(members, key=lambda m: m[0].encode()):
                x, y = positions[s]
                cell = (col_of[x], row_of[y])
                if cell in cell_lane:
                    raise PreconditionError(
                        f"P1: two lane sources of group {key} share position {(x, y)}"
                    )
                if d in dsts:
                    raise PreconditionError(
                        f"D3: two lanes of group {key} share destination {locations[d]}"
                    )
                dx, dy = positions[d]
                if dst_col.setdefault(cell[0], dx) != dx:
                    raise PreconditionError(
                        f"P2: source column x={x} of group {key} maps to two "
                        "destination columns"
                    )
                if dst_row.setdefault(cell[1], dy) != dy:
                    raise PreconditionError(
                        f"P2: source row y={y} of group {key} maps to two "
                        "destination rows"
                    )
                dsts.add(d)
                lane = Lane(len(lanes), addr, s, d, k, cell[0], cell[1])
                lanes.append(lane)
                cell_lane[cell] = lane.index
                lane_from[s] = lane.index
                idxs.append(lane.index)
            groups.append(BusGroup(k, key, xs, ys, tuple(idxs), cell_lane, lane_from))

        out_lanes: list[list[int]] = [[] for _ in locations]
        in_lanes: list[list[int]] = [[] for _ in locations]
        for lane in lanes:
            out_lanes[lane.src].append(lane.index)
            in_lanes[lane.dst].append(lane.index)

        slots: list[tuple[int, int]] = []
        for zone_id, zone in enumerate(arch.zones):
            for w_a, w_b in zone.entangling_pairs:
                for site in range(arch.sites_per_word):
                    a = location_index[LocationAddress(zone_id, w_a, site).encode()]
                    b = location_index[LocationAddress(zone_id, w_b, site).encode()]
                    slots.append((a, b))
        partner_of = {a: b for a, b in slots} | {b: a for a, b in slots}

        if capacity is None:
            capacity = arch.aod_capacity
        return cls(
            arch=arch,
            locations=tuple(locations),
            location_index=location_index,
            positions=tuple(positions),
            lanes=tuple(lanes),
            groups=tuple(groups),
            capacity=capacity,
            out_lanes=tuple(tuple(x) for x in out_lanes),
            in_lanes=tuple(tuple(x) for x in in_lanes),
            slots=tuple(slots),
            partner_of=partner_of,
        )

    @classmethod
    def from_json(
        cls, text: str, capacity: tuple[int, int] | None = None
    ) -> RoutingModel:
        return cls.from_arch(ArchSpec.from_json_validated(text), capacity)

    def index_of(self, loc: LocationAddress) -> int:
        return self.location_index[loc.encode()]

    def distances(
        self, origin: int, blocked: frozenset[int], reverse: bool = False
    ) -> list[int | None]:
        """Lane-graph BFS distances from ``origin`` (to it, if ``reverse``).

        Blocked locations are never entered. One shot moves an atom along at
        most one lane, so these are exact lower bounds on the shots an atom
        needs, whatever the other atoms do.
        """
        dist: list[int | None] = [None] * len(self.locations)
        dist[origin] = 0
        queue = deque([origin])
        while queue:
            v = queue.popleft()
            step = dist[v]
            assert step is not None
            edges = self.in_lanes[v] if reverse else self.out_lanes[v]
            for li in edges:
                lane = self.lanes[li]
                w = lane.src if reverse else lane.dst
                if dist[w] is None and w not in blocked:
                    dist[w] = step + 1
                    queue.append(w)
        return dist

    def distances_to_set(
        self, targets: Iterable[int], blocked: frozenset[int]
    ) -> list[int | None]:
        """Lane-graph distance from every location to the nearest of ``targets``."""
        dist: list[int | None] = [None] * len(self.locations)
        queue: deque[int] = deque()
        for t in targets:
            if dist[t] is None:
                dist[t] = 0
                queue.append(t)
        while queue:
            v = queue.popleft()
            step = dist[v]
            assert step is not None
            for li in self.in_lanes[v]:
                w = self.lanes[li].src
                if dist[w] is None and w not in blocked:
                    dist[w] = step + 1
                    queue.append(w)
        return dist

    def summary(self) -> dict[str, int]:
        """Size parameters that drive the encoding size."""
        return {
            "locations": len(self.locations),
            "lanes": len(self.lanes),
            "groups": len(self.groups),
            "max_cols": max((len(g.xs) for g in self.groups), default=0),
            "max_rows": max((len(g.ys) for g in self.groups), default=0),
            "grid_cells": sum(len(g.xs) * len(g.ys) for g in self.groups),
        }


@dataclass(frozen=True)
class RoutingInstance:
    """A routing problem, with a fixed or a placement goal.

    ``initial`` maps every atom to its start location. ``target`` maps some
    atoms to where they must end. ``pairs`` lists CZ pairs: each pair must end
    filling one entangling slot of the model, in either order (the slot is
    part of the answer, so this is placement and routing at once). Atoms in no
    pair and with no target are free; when ``pairs`` is non-empty, no two such
    *spectators* may end in one slot, since that would be an accidental CZ.
    ``blocked`` locations hold immovable obstacles: never a lane source (B1)
    and never a landing site (D2). All maps use location indices.
    """

    model: RoutingModel
    initial: Mapping[int, int]
    target: Mapping[int, int]
    blocked: frozenset[int] = frozenset()
    pairs: tuple[tuple[int, int], ...] = ()
    next_pairs: tuple[tuple[int, int], ...] = ()
    """The following CZ layer, for lookahead. When set, ``pairs`` is placed at
    an intermediate step the solver chooses (its CZ moment) and ``next_pairs``
    must hold at the end; the objective is the total over both layers."""

    def __post_init__(self) -> None:
        if len(set(self.initial.values())) != len(self.initial):
            raise ValueError("two atoms share an initial location")
        if len(set(self.target.values())) != len(self.target):
            raise ValueError("two atoms share a target location")
        if not set(self.target) <= set(self.initial):
            raise ValueError("a target names an atom with no initial location")
        if self.blocked & set(self.initial.values()):
            raise ValueError("an atom starts on a blocked location")
        if self.blocked & set(self.target.values()):
            raise ValueError("an atom targets a blocked location")
        in_pairs = [q for pair in self.pairs for q in pair]
        if len(set(in_pairs)) != len(in_pairs):
            raise ValueError("an atom is in two pairs, or paired with itself")
        if not set(in_pairs) <= set(self.initial):
            raise ValueError("a pair names an atom with no initial location")
        if set(in_pairs) & set(self.target):
            raise ValueError("a paired atom also has a fixed target")
        if self.pairs and not self.model.slots:
            raise ValueError("the architecture has no entangling slots")
        later = [q for pair in self.next_pairs for q in pair]
        if len(set(later)) != len(later):
            raise ValueError("an atom is in two next pairs, or paired with itself")
        if not set(later) <= set(self.initial):
            raise ValueError("a next pair names an atom with no initial location")
        if set(later) & set(self.target):
            raise ValueError("a next-paired atom also has a fixed target")
        if self.next_pairs and not self.pairs:
            raise ValueError("next_pairs needs a current layer in pairs")

    @classmethod
    def from_addresses(
        cls,
        model: RoutingModel,
        initial: Mapping[int, LocationAddress],
        target: Mapping[int, LocationAddress],
        blocked: Iterable[LocationAddress] = (),
        pairs: Iterable[tuple[int, int]] = (),
    ) -> RoutingInstance:
        return cls(
            model,
            {q: model.index_of(loc) for q, loc in initial.items()},
            {q: model.index_of(loc) for q, loc in target.items()},
            frozenset(model.index_of(loc) for loc in blocked),
            tuple(pairs),
        )

    @property
    def qubits(self) -> tuple[int, ...]:
        return tuple(sorted(self.initial))

    @property
    def paired(self) -> frozenset[int]:
        return frozenset(q for pair in self.pairs for q in pair)

    @property
    def final_pairs(self) -> tuple[tuple[int, int], ...]:
        """The layer that must hold at the end: ``next_pairs`` if set."""
        return self.next_pairs if self.next_pairs else self.pairs

    def spectators_of(self, pairs: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
        """Atoms in none of ``pairs`` and with no fixed target."""
        paired = {q for pair in pairs for q in pair}
        return tuple(q for q in self.qubits if q not in paired and q not in self.target)

    @property
    def spectators(self) -> tuple[int, ...]:
        """Spectators of the final layer (only meaningful with pairs)."""
        return self.spectators_of(self.final_pairs)

    def layer_reached(
        self, pairs: tuple[tuple[int, int], ...], state: Mapping[int, int]
    ) -> bool:
        """Every pair of ``pairs`` fills a slot and no two spectators share one."""
        partner = self.model.partner_of
        for a, b in pairs:
            if partner.get(state[a]) != state[b]:
                return False
        if pairs:
            spectator_locs = {state[q] for q in self.spectators_of(pairs)}
            for loc in spectator_locs:
                if partner.get(loc) in spectator_locs:
                    return False
        return True

    def goal_reached(self, final: Mapping[int, int]) -> bool:
        """Whether ``final`` (atom -> location) meets every target and the final layer."""
        if any(final.get(q) != v for q, v in self.target.items()):
            return False
        return self.layer_reached(self.final_pairs, final)

    def pair_finals(
        self, horizon: int, pairs: tuple[tuple[int, int], ...] | None = None
    ) -> dict[int, set[int]] | None:
        """Final locations each paired atom can take within ``horizon`` shots.

        Atom ``a`` of pair ``(a, b)`` may end at ``u`` only if some slot
        ``{u, v}`` has ``d(a, u) <= horizon`` and ``d(b, v) <= horizon``.
        ``None`` if some pair has no such slot.
        """
        out: dict[int, set[int]] = {}
        for a, b in self.final_pairs if pairs is None else pairs:
            da = self.model.distances(self.initial[a], self.blocked)
            db = self.model.distances(self.initial[b], self.blocked)
            fa: set[int] = set()
            fb: set[int] = set()
            for u, v in self.model.slots:
                for x, y in ((u, v), (v, u)):
                    if x in self.blocked or y in self.blocked:
                        continue
                    dx, dy = da[x], db[y]
                    if dx is not None and dy is not None and max(dx, dy) <= horizon:
                        fa.add(x)
                        fb.add(y)
            if not fa:
                return None
            out[a], out[b] = fa, fb
        return out

    def lower_bound(self) -> int | None:
        """Largest per-atom (or per-pair) distance bound; ``None`` if unreachable.

        A fixed target contributes ``dist(initial, target)``; a pair contributes
        the best slot's ``max(dist(a, u), dist(b, v))`` over both orders. With
        lookahead, both layers count (each must be reached from the start).
        """
        best = 0
        for q, goal in self.target.items():
            d = self.model.distances(self.initial[q], self.blocked)[goal]
            if d is None:
                return None
            best = max(best, d)
        for layer in (self.pairs, self.next_pairs):
            layer_best = self.pairs_lower_bound(layer)
            if layer_best is None:
                return None
            best = max(best, layer_best)
        return best

    def pairs_lower_bound(self, pairs: tuple[tuple[int, int], ...]) -> int | None:
        """Distance bound for placing ``pairs`` from the start; ``None`` if impossible."""
        best = 0
        for a, b in pairs:
            da = self.model.distances(self.initial[a], self.blocked)
            db = self.model.distances(self.initial[b], self.blocked)
            pair_best: int | None = None
            for u, v in self.model.slots:
                for x, y in ((u, v), (v, u)):
                    if x in self.blocked or y in self.blocked:
                        continue
                    dx, dy = da[x], db[y]
                    if dx is not None and dy is not None:
                        cost = max(dx, dy)
                        pair_best = cost if pair_best is None else min(pair_best, cost)
            if pair_best is None:
                return None
            best = max(best, pair_best)
        return best
