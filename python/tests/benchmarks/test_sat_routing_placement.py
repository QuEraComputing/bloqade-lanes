"""Tests for joint placement and routing: CZ pairs must end in a common slot."""

import random
from pathlib import Path

import pytest

pytest.importorskip("pysat")

from benchmarks.sat_routing.model import RoutingInstance, RoutingModel
from benchmarks.sat_routing.oracle import bfs_optimum
from benchmarks.sat_routing.replay import PlanError, replay
from benchmarks.sat_routing.solve import solve_optimal

ARCH = Path(__file__).resolve().parents[1] / "fixtures" / "arch"
SMALL = [
    ARCH / "gate_1x2_s4_diagonal_hypercube.json",
    ARCH / "gate_2x2_s4_hypercube_hypercube.json",
    ARCH / "gate_4x2_s2_hypercube_hypercube.json",
    ARCH / "site_bus_scoping_two_zone.json",
]


def _model(path: Path, capacity: tuple[int, int] | None = None) -> RoutingModel:
    return RoutingModel.from_json(path.read_text(encoding="utf-8"), capacity)


def test_slots_are_the_entangling_word_pairs_site_by_site():
    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    # Two entangling word pairs, four sites each.
    assert len(model.slots) == 8
    for u, v in model.slots:
        partner = model.arch.get_cz_partner(model.locations[u])
        assert partner is not None and model.index_of(partner) == v
        assert model.partner_of[u] == v and model.partner_of[v] == u


def _random_pair_instance(model: RoutingModel, rng: random.Random) -> RoutingInstance:
    nloc = len(model.locations)
    n = rng.randint(2, min(5, nloc // 2))
    npairs = rng.randint(1, n // 2)
    nb = rng.randint(0, min(2, nloc - n - 1))
    locs = rng.sample(range(nloc), n + nb)
    return RoutingInstance(
        model,
        {q: locs[q] for q in range(n)},
        {},
        frozenset(locs[n:]),
        tuple((2 * i, 2 * i + 1) for i in range(npairs)),
    )


@pytest.mark.parametrize("cap", [None, (2, 1)], ids=["uncapped", "cap2x1"])
@pytest.mark.parametrize("path", SMALL, ids=lambda p: p.stem)
def test_placement_optimum_matches_brute_force_bfs(path: Path, cap):
    model = _model(path, cap)
    rng = random.Random(f"pairs-{path.stem}-{cap}")
    for _ in range(3):
        inst = _random_pair_instance(model, rng)
        report = solve_optimal(inst, max_horizon=10)
        oracle = bfs_optimum(inst, max_depth=10, max_states=20_000)
        if not oracle.complete:
            continue
        assert report.optimum == oracle.optimum
        if report.plan is not None:
            states = replay(inst, report.plan.lane_addresses(model.lanes))
            assert inst.goal_reached(states[-1])


def test_either_orientation_and_any_slot_counts():
    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    u, v = model.slots[0]
    for start in ((u, v), (v, u)):
        inst = RoutingInstance(model, dict(enumerate(start)), {}, pairs=((0, 1),))
        assert solve_optimal(inst).optimum == 0
    # Two atoms already filling a slot need nothing, wherever the slot is.
    for u, v in model.slots:
        inst = RoutingInstance(model, {0: v, 1: u}, {}, pairs=((0, 1),))
        assert inst.lower_bound() == 0


def test_two_spectators_must_leave_a_shared_slot():
    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    (a, b), (c, d) = model.slots[0], model.slots[1]
    placed = RoutingInstance(model, {0: a, 1: b}, {}, pairs=((0, 1),))
    assert solve_optimal(placed).optimum == 0
    # Spectators 2 and 3 sit in one slot: an accidental CZ until one moves.
    crowded = RoutingInstance(model, {0: a, 1: b, 2: c, 3: d}, {}, pairs=((0, 1),))
    report = solve_optimal(crowded, max_horizon=6)
    assert report.optimum == bfs_optimum(crowded, max_depth=6).optimum
    assert report.optimum is not None and report.optimum >= 1
    assert report.plan is not None
    states = replay(crowded, report.plan.lane_addresses(model.lanes))
    assert crowded.goal_reached(states[-1])
    with pytest.raises(PlanError):
        replay(crowded, [])


def _two_layer_instance(model: RoutingModel, rng: random.Random) -> RoutingInstance:
    nloc = len(model.locations)
    n = rng.randint(3, min(5, nloc // 2))
    order = list(range(n))
    rng.shuffle(order)
    now = tuple((order[2 * i], order[2 * i + 1]) for i in range(rng.randint(1, n // 2)))
    rng.shuffle(order)
    nxt = tuple((order[2 * i], order[2 * i + 1]) for i in range(rng.randint(1, n // 2)))
    locs = rng.sample(range(nloc), n)
    return RoutingInstance(model, dict(enumerate(locs)), {}, pairs=now, next_pairs=nxt)


@pytest.mark.parametrize("path", SMALL[:3], ids=lambda p: p.stem)
def test_lookahead_optimum_matches_brute_force_bfs(path: Path):
    model = _model(path)
    rng = random.Random(f"lookahead-{path.stem}")
    for _ in range(3):
        inst = _two_layer_instance(model, rng)
        report = solve_optimal(inst, max_horizon=10)
        oracle = bfs_optimum(inst, max_depth=10, max_states=20_000)
        if not oracle.complete:
            continue
        assert report.optimum == oracle.optimum
        if report.plan is not None:
            replay(
                inst, report.plan.lane_addresses(model.lanes), report.plan.milestones
            )


def test_joint_two_layer_plan_is_never_worse_than_greedy():
    from benchmarks.sat_routing.encoding import EncodingOptions

    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    rng = random.Random(5)
    for _ in range(3):
        inst = _two_layer_instance(model, rng)
        first = solve_optimal(
            RoutingInstance(model, inst.initial, {}, pairs=inst.pairs)
        )
        assert first.plan is not None and first.optimum is not None
        second = solve_optimal(
            RoutingInstance(model, first.plan.states[-1], {}, pairs=inst.next_pairs)
        )
        assert second.optimum is not None
        greedy = first.optimum + second.optimum
        lex = solve_optimal(inst, options=EncodingOptions(first_cz_by=first.optimum))
        joint = solve_optimal(inst)
        assert joint.optimum is not None and lex.optimum is not None
        assert joint.optimum <= lex.optimum <= greedy
        assert lex.plan is not None and lex.plan.milestones[0] <= first.optimum


def test_lookahead_replay_needs_the_cz_step():
    model = _model(ARCH / "gate_2x2_s4_hypercube_hypercube.json")
    inst = _two_layer_instance(model, random.Random(1))
    report = solve_optimal(inst, max_horizon=10)
    assert report.plan is not None
    layers = report.plan.lane_addresses(model.lanes)
    replay(inst, layers, report.plan.milestones)
    with pytest.raises(PlanError):
        replay(inst, layers)
