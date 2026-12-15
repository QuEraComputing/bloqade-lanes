"""Tests for the exact SAT routing formulation (``benchmarks.sat_routing``).

The encoding is checked from two sides: every plan it returns is replayed
through the Rust execution model (soundness), and its optimum is compared
with a brute-force BFS whose successor relation is decided by the Rust
validator (exactness).
"""

import json
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("pysat")

from benchmarks.sat_routing.encoding import EncodingOptions
from benchmarks.sat_routing.model import RoutingInstance, RoutingModel
from benchmarks.sat_routing.oracle import (
    accepted_lane_subsets,
    bfs_optimum,
    static_rectangles,
)
from benchmarks.sat_routing.replay import PlanError, replay
from benchmarks.sat_routing.solve import solve_horizon, solve_optimal

from bloqade.lanes.arch.spec import ArchSpec
from bloqade.lanes.bytecode._native import AtomStateData, LocationAddress
from bloqade.lanes.bytecode.exceptions import MoveValidationError

TESTS = Path(__file__).resolve().parents[1]
ARCH = TESTS / "fixtures" / "arch"
BEHAVIOUR = (
    TESTS.parents[1] / "crates/bloqade-lanes-search/tests/fixtures/behaviour/arch"
)

SMALL_ARCHS = [
    ARCH / "gate_1x4_s3_hypercube_all_to_all.json",
    ARCH / "gate_1x2_s4_diagonal_hypercube.json",
    ARCH / "gate_4x2_s2_hypercube_hypercube.json",
    ARCH / "site_bus_scoping_two_zone.json",
    BEHAVIOUR / "chain_with_siding.json",
    BEHAVIOUR / "site_mapped_word_bus.json",
]


def _model(path: Path, capacity: tuple[int, int] | None = None) -> RoutingModel:
    return RoutingModel.from_json(path.read_text(encoding="utf-8"), capacity)


def _loc(word: int, site: int) -> LocationAddress:
    return LocationAddress(0, word, site)


@pytest.mark.parametrize("path", SMALL_ARCHS, ids=lambda p: p.stem)
def test_model_lanes_match_the_arch_spec_enumeration(path: Path):
    model = _model(path)
    spec = ArchSpec(model.arch)
    expected = {
        lane.encode()
        for lane in spec.iter_all_lanes()
        if model.arch.lane_endpoints(lane._inner) is not None
    }
    assert {lane.address.encode() for lane in model.lanes} == expected


@pytest.mark.parametrize("path", SMALL_ARCHS, ids=lambda p: p.stem)
def test_accepted_lane_groups_are_exactly_column_row_products(path: Path):
    model = _model(path)
    for group in model.groups:
        if len(group.lanes) > 12:
            continue
        products = {
            frozenset(group.lane_from[s] for s in rect.srcs)
            for rect in static_rectangles(model, group)
        }
        assert accepted_lane_subsets(model, group) == products, group.label


def test_conveyor_chain_moves_two_atoms_in_one_shot():
    # Site bus 0 carries s0 -> s1 and s1 -> s2: the atom on s1 vacates in the
    # same shot the atom from s0 lands there (the D2 exemption).
    model = _model(BEHAVIOUR / "chain_with_siding.json")
    inst = RoutingInstance.from_addresses(
        model,
        {0: _loc(0, 0), 1: _loc(0, 1)},
        {0: _loc(0, 1), 1: _loc(0, 2)},
    )
    report = solve_optimal(inst, max_horizon=5)
    assert report.status == "optimal" and report.optimum == 1
    assert report.plan is not None
    (shot,) = report.plan.shots
    assert shot.movers == 2
    replay(inst, report.plan.lane_addresses(model.lanes))


def test_a_parked_atom_forces_a_longer_route():
    # Alone, atom 0 runs s0 -> s1 -> s2 along word 0 in two shots. With atom 1
    # parked on s1 (its target), atom 0 may not land on it (D2), so the plan
    # must detour or shuffle atom 1 out and back.
    model = _model(BEHAVIOUR / "chain_with_siding.json")
    alone = RoutingInstance.from_addresses(model, {0: _loc(0, 0)}, {0: _loc(0, 2)})
    assert solve_optimal(alone, max_horizon=8).optimum == 2
    parked = RoutingInstance.from_addresses(
        model,
        {0: _loc(0, 0), 1: _loc(0, 1)},
        {0: _loc(0, 2), 1: _loc(0, 1)},
    )
    report = solve_optimal(parked, max_horizon=8)
    assert report.optimum is not None and report.optimum > 2
    assert report.optimum == bfs_optimum(parked, max_depth=8).optimum
    assert report.plan is not None
    replay(parked, report.plan.lane_addresses(model.lanes))


def test_blocked_site_is_never_entered():
    model = _model(BEHAVIOUR / "chain_with_siding.json")
    inst = RoutingInstance.from_addresses(
        model, {0: _loc(0, 0)}, {0: _loc(0, 2)}, blocked=[_loc(0, 1)]
    )
    assert inst.lower_bound() == 4
    report = solve_optimal(inst, max_horizon=8)
    assert report.optimum == 4


def test_replay_rejects_a_shot_through_a_blocked_site():
    model = _model(BEHAVIOUR / "chain_with_siding.json")
    inst = RoutingInstance.from_addresses(
        model, {0: _loc(0, 0)}, {0: _loc(0, 1)}, blocked=[_loc(0, 2)]
    )
    group = next(g for g in model.groups if g.label == "z0:site0:fwd")
    lane = model.lanes[group.lane_from[model.index_of(_loc(0, 1))]]
    with pytest.raises(PlanError):
        replay(inst, [[lane.address]])


def test_capacity_caps_the_shot_and_raises_the_optimum():
    path = ARCH / "gate_1x8_s1_hypercube_all_to_all.json"
    starts = [0, 1, 2, 3]
    goals = [4, 5, 6, 7]
    optima = {}
    for cap in (None, (1, 1)):
        model = _model(path, cap)
        inst = RoutingInstance(
            model, dict(enumerate(starts)), dict(enumerate(goals)), frozenset()
        )
        report = solve_optimal(inst, max_horizon=12)
        assert report.plan is not None
        replay(inst, report.plan.lane_addresses(model.lanes))
        if cap is not None:
            assert all(len(s.lanes) == 1 for s in report.plan.shots)
        optima[cap] = report.optimum
        assert bfs_optimum(inst, max_depth=12).optimum == report.optimum
    assert optima[(1, 1)] is not None and optima[None] is not None
    assert optima[(1, 1)] > optima[None]


def _random_instance(model: RoutingModel, rng: random.Random) -> RoutingInstance:
    nloc = len(model.locations)
    n = rng.randint(1, min(4, nloc // 2))
    nb = rng.randint(0, min(2, nloc - 2 * n))
    locs = rng.sample(range(nloc), 2 * n + nb)
    target = {q: locs[n + q] for q in range(n)}
    if rng.random() < 0.3:
        target.pop(0)
    return RoutingInstance(
        model, {q: locs[q] for q in range(n)}, target, frozenset(locs[2 * n :])
    )


@pytest.mark.parametrize("cap", [None, (2, 1)], ids=["uncapped", "cap2x1"])
@pytest.mark.parametrize("path", SMALL_ARCHS, ids=lambda p: p.stem)
def test_sat_optimum_matches_brute_force_bfs(path: Path, cap):
    model = _model(path, cap)
    rng = random.Random(f"{path.stem}-{cap}")
    for _ in range(3):
        inst = _random_instance(model, rng)
        report = solve_optimal(inst, max_horizon=10)
        oracle = bfs_optimum(inst, max_depth=10, max_states=20_000)
        if not oracle.complete:
            continue
        assert report.optimum == oracle.optimum, (inst.initial, inst.target)
        if report.plan is not None:
            assert len(report.plan.shots) == report.optimum
            states = replay(inst, report.plan.lane_addresses(model.lanes))
            assert states == [dict(s) for s in report.plan.states]


@pytest.mark.parametrize(
    "options",
    [
        EncodingOptions(distance_pruning=False),
        EncodingOptions(tight_tones=False),
        EncodingOptions(idle_at_end=False),
        EncodingOptions(location_amo=True),
    ],
    ids=["no-distance-pruning", "all-tones", "free-idle", "location-amo"],
)
def test_pruning_and_redundancy_options_keep_the_optimum(options):
    model = _model(ARCH / "gate_4x2_s2_hypercube_hypercube.json")
    rng = random.Random(7)
    for _ in range(3):
        inst = _random_instance(model, rng)
        base = solve_optimal(inst, max_horizon=10)
        other = solve_optimal(inst, max_horizon=10, options=options)
        assert base.optimum == other.optimum
        if other.plan is not None:
            replay(inst, other.plan.lane_addresses(model.lanes))


def test_horizon_below_the_optimum_is_unsat():
    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    inst = RoutingInstance(
        model, {0: 0, 1: 1, 2: 2}, {0: 13, 1: 14, 2: 15}, frozenset()
    )
    report = solve_optimal(inst, max_horizon=10)
    assert report.optimum is not None
    below, plan = solve_horizon(inst, report.optimum - 1)
    assert below.sat is False and plan is None


@pytest.mark.skipif(sys.platform != "linux", reason="deadline uses os.fork")
def test_time_limit_is_enforced_for_cadical():
    # PySAT cannot interrupt CaDiCaL, so the limit is enforced by killing a
    # forked child; a 1 ms budget on a refutation that takes far longer must
    # come back as "unknown" rather than run to completion.
    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    starts = [0, 2, 4, 6, 9, 11, 13, 15]
    goals = [15, 13, 11, 9, 6, 4, 2, 0]
    inst = RoutingInstance(
        model, dict(enumerate(starts)), dict(enumerate(goals)), frozenset()
    )
    result, plan = solve_horizon(inst, 6, time_limit_s=0.001)
    assert result.sat is None and plan is None


def _spec_json(
    words: list[list[list[int]]],
    site_buses: list[dict[str, list[int]]],
    word_buses: list[dict[str, list[int]]],
    capacity: tuple[int, int] | None = None,
) -> str:
    nx = 1 + max(x for w in words for x, _ in w)
    ny = 1 + max(y for w in words for _, y in w)
    spec: dict[str, object] = {
        "version": "2.0",
        "words": [{"sites": w} for w in words],
        "zones": [
            {
                "name": "z",
                "grid": {
                    "x_start": 0.0,
                    "y_start": 0.0,
                    "x_spacing": [1.0] * (nx - 1),
                    "y_spacing": [1.0] * (ny - 1),
                },
                "site_buses": site_buses,
                "word_buses": word_buses,
                "words_with_site_buses": [0] if site_buses else [],
                "sites_with_word_buses": (
                    list(range(len(words[0]))) if word_buses else []
                ),
                "entangling_pairs": [],
            }
        ],
        "zone_buses": [],
        "modes": [{"name": "default", "zones": [0], "bitstring_order": []}],
    }
    if capacity is not None:
        spec["aod_capacity"] = {"x": capacity[0], "y": capacity[1]}
    return json.dumps(spec)


def test_grid_puzzle_reduction_is_a_valid_spec_with_the_grid_lane_graph():
    # Note §4: two lockstep shift buses on an m x m word, AOD capacity 1x1.
    m = 3
    sites = [[c, r] for r in range(m) for c in range(m)]
    idx = {(c, r): i for i, (c, r) in enumerate(sites)}
    right = {
        "src": [idx[c, r] for r in range(m) for c in range(m - 1)],
        "dst": [idx[c + 1, r] for r in range(m) for c in range(m - 1)],
    }
    down = {
        "src": [idx[c, r] for r in range(m - 1) for c in range(m)],
        "dst": [idx[c, r + 1] for r in range(m - 1) for c in range(m)],
    }
    model = RoutingModel.from_json(_spec_json([sites], [right, down], [], (1, 1)))
    edges = {(lane.src, lane.dst) for lane in model.lanes}
    grid = {
        (idx[c, r], idx[c + dc, r + dr])
        for (c, r) in idx
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))
        if (c + dc, r + dr) in idx
    }
    assert edges == grid


def test_best_single_shot_is_a_maximum_edge_biclique():
    # Note §4: atoms on every source of a word bus, and on the destination of
    # every cell that is not an edge of H; a valid shot is a biclique of H.
    a, b = 3, 2
    w0 = [[c, r] for r in range(b) for c in range(a)]
    w1 = [[c, r + b] for r in range(b) for c in range(a)]
    model = RoutingModel.from_json(_spec_json([w0, w1], [], [{"src": [0], "dst": [1]}]))
    group = next(g for g in model.groups if g.label == "z0:word0:fwd")
    rects = static_rectangles(model, group)
    rng = random.Random(1)
    for _ in range(5):
        edges = {(i, j) for i in range(a) for j in range(b) if rng.random() < 0.6}
        locs: dict[int, LocationAddress] = {}
        for (i, j), li in group.cell_lane.items():
            lane = model.lanes[li]
            locs[len(locs)] = model.locations[lane.src]
            if (i, j) not in edges:
                locs[len(locs)] = model.locations[lane.dst]
        state = AtomStateData.from_qubit_locations(locs)
        best_shot = 0
        for rect in rects:
            try:
                token = state.validate_moves(list(rect.lanes), model.arch)
            except MoveValidationError:
                continue
            best_shot = max(best_shot, len(token.movers))
        best_biclique = max(
            (
                len(cols) * len(rows)
                for cols in _subsets(range(a))
                for rows in _subsets(range(b))
                if all((i, j) in edges for i in cols for j in rows)
            ),
            default=0,
        )
        assert best_shot == best_biclique


def _subsets(items: range) -> list[tuple[int, ...]]:
    from itertools import combinations

    pool = list(items)
    return [c for r in range(1, len(pool) + 1) for c in combinations(pool, r)]
