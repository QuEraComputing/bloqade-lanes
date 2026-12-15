"""Tests for the toggle-game reduction and counterexample (note §4.1)."""

import random
from pathlib import Path

import pytest

pytest.importorskip("pysat")

from benchmarks.sat_routing.hardness import (
    cover_number,
    double_pinwheel,
    gemini_toggle_instance,
    partition_number,
    toggle_numbers,
    toggle_plan_exists,
    word_bus_instance,
)
from benchmarks.sat_routing.model import RoutingModel
from benchmarks.sat_routing.replay import replay
from benchmarks.sat_routing.solve import solve_optimal

from bloqade.lanes.bytecode._native import Direction

GEMINI_PHYSICAL = (
    Path(__file__).resolve().parents[2]
    / "bloqade/lanes/arch/gemini/physical/_physical_spec.json"
)


def test_toggle_value_is_sandwiched_between_cover_and_partition():
    rng = random.Random(0)
    for _ in range(20):
        edges = {(c, r) for c in range(3) for r in range(4) if rng.random() < 0.7}
        if not edges:
            continue
        f, bp, bc = toggle_numbers(edges)
        assert bc <= f <= bp
        assert bp == partition_number(edges)
        assert bc == cover_number(edges)


def test_crown_graph_needs_a_full_partition():
    crown = {(i, j) for i in range(4) for j in range(4) if i != j}
    assert toggle_numbers(crown) == (4, 4, 4)


def test_routing_on_gemini_physical_is_the_toggle_game():
    # Blocking everything but one site bus's matching on chosen columns leaves
    # exactly the toggle game; the routing optimum must equal its value.
    model = RoutingModel.from_json(GEMINI_PHYSICAL.read_text(encoding="utf-8"))
    rng = random.Random(3)
    for _ in range(3):
        edges = {(c, r) for c in range(4) for r in range(5) if rng.random() < 0.7}
        f, _, _ = toggle_numbers(edges)
        report = solve_optimal(gemini_toggle_instance(model, edges), max_horizon=12)
        assert report.optimum == f


def test_double_pinwheel_toggle_value_beats_every_partition():
    edges, core = double_pinwheel()
    assert len(edges) == 47 and core <= edges
    assert cover_number(edges) == 10
    assert partition_number(edges) == 13
    assert not toggle_plan_exists(edges, 10)
    assert toggle_plan_exists(edges, 11)


def test_optimal_routing_on_the_double_pinwheel_moves_atoms_back():
    edges, _ = double_pinwheel()
    inst = word_bus_instance(edges)
    report = solve_optimal(inst, max_horizon=13)
    assert report.optimum == 11 and report.plan is not None
    replay(inst, report.plan.lane_addresses(inst.model.lanes))
    directions = {
        inst.model.lanes[shot.lanes[0]].address.direction for shot in report.plan.shots
    }
    assert Direction.BACKWARD in directions


def test_bus_schedule_bound_is_a_lower_bound_and_tight_on_small_gemini_staging():
    from benchmarks.sat_routing.experiments import (
        make_cz_staging_instance,
        make_instance,
    )
    from benchmarks.sat_routing.relaxation import bus_schedule_bound

    model = RoutingModel.from_json(GEMINI_PHYSICAL.read_text(encoding="utf-8"))
    for seed in range(3):
        inst = make_cz_staging_instance(model, 4, seed)
        bound = bus_schedule_bound(inst, time_limit_s=60)
        exact = solve_optimal(inst, max_horizon=12)
        assert bound.status == "proved" and bound.value == exact.optimum
    small = RoutingModel.from_json(
        (
            Path(__file__).resolve().parents[1]
            / "fixtures/arch/gate_2x2_s4_hypercube_hypercube.json"
        ).read_text(encoding="utf-8")
    )
    for seed in range(4):
        inst = make_instance(small, 4, 0, seed)
        bound = bus_schedule_bound(inst, time_limit_s=60)
        exact = solve_optimal(inst, max_horizon=14)
        assert bound.status == "proved"
        assert exact.optimum is not None and bound.value <= exact.optimum
