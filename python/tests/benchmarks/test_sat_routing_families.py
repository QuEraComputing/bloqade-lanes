"""Tests for the hypercube (H) and shift (S) architecture families."""

import math

import pytest

pytest.importorskip("pysat")

from benchmarks.sat_routing.encoding import EncodingOptions
from benchmarks.sat_routing.experiments import make_instance
from benchmarks.sat_routing.families import (
    hypercube_bus_bound,
    hypercube_grid,
    hypercube_required_groups,
    shift_grid,
)
from benchmarks.sat_routing.model import RoutingModel
from benchmarks.sat_routing.relaxation import bus_schedule_bound
from benchmarks.sat_routing.replay import replay
from benchmarks.sat_routing.solve import solve_optimal


@pytest.mark.parametrize("rows,cols", [(2, 2), (4, 4), (4, 8), (8, 8)])
def test_hypercube_family_structure(rows: int, cols: int):
    model = RoutingModel.from_json(hypercube_grid(rows, cols))
    n = rows * cols
    summary = model.summary()
    assert summary["lanes"] == n * int(math.log2(n))
    assert summary["groups"] == 2 * int(math.log2(n))
    assert summary["grid_cells"] == summary["lanes"]  # full grids, no holes
    assert len(model.slots) == n // 2


@pytest.mark.parametrize("rows,cols", [(2, 2), (4, 4), (4, 6), (6, 6)])
def test_shift_family_structure(rows: int, cols: int):
    model = RoutingModel.from_json(shift_grid(rows, cols))
    n = rows * cols
    summary = model.summary()
    assert summary["lanes"] == n * (rows + cols - 2)
    assert summary["groups"] == 2 * (rows + cols - 2)
    assert summary["grid_cells"] == summary["lanes"]
    assert len(model.slots) == n // 2


@pytest.mark.parametrize("rows,cols", [(4, 4), (4, 8)])
def test_hypercube_bus_bound_is_the_exact_relaxation_and_a_lower_bound(rows, cols):
    model = RoutingModel.from_json(hypercube_grid(rows, cols))
    for seed in range(3):
        inst = make_instance(model, 4, 0, seed)
        closed = hypercube_bus_bound(dict(inst.target), dict(inst.initial), rows, cols)
        relaxed = bus_schedule_bound(inst, time_limit_s=60)
        assert relaxed.status == "proved" and relaxed.value == closed
        exact = solve_optimal(inst, max_horizon=16)
        assert exact.optimum is not None and closed <= exact.optimum


def test_required_groups_keep_the_optimum_on_hypercubes():
    model = RoutingModel.from_json(hypercube_grid(4, 8))
    for seed in range(3):
        inst = make_instance(model, 6, 0, seed)
        target, initial = dict(inst.target), dict(inst.initial)
        bound = hypercube_bus_bound(target, initial, 4, 8)
        required = hypercube_required_groups(model, target, initial, 4, 8)
        assert len(required) == bound
        plain = solve_optimal(inst, max_horizon=16)
        hinted = solve_optimal(
            inst,
            max_horizon=16,
            lower_bound_hint=bound,
            options=EncodingOptions(required_groups=required),
        )
        assert plain.optimum == hinted.optimum
        assert hinted.plan is not None
        replay(inst, hinted.plan.lane_addresses(model.lanes))


@pytest.mark.parametrize("rows,cols", [(4, 4), (4, 6)])
def test_shift_family_bus_bound_respects_the_binary_ceiling(rows, cols):
    model = RoutingModel.from_json(shift_grid(rows, cols))
    ceiling = 2 * math.ceil(math.log2(rows)) + 2 * math.ceil(math.log2(cols))
    for seed in range(3):
        inst = make_instance(model, 4, 0, seed)
        bound = bus_schedule_bound(inst, time_limit_s=60)
        assert bound.status == "proved" and bound.value <= ceiling
        exact = solve_optimal(inst, max_horizon=16)
        assert exact.optimum is not None and bound.value <= exact.optimum


def test_hypercube_grids_contain_the_toggle_game():
    # Note §4.2: keep source columns with bit 0 clear and even parity in the
    # other bits, and rows of even parity; block the rest. Only the bit-0
    # column matching survives, so routing is the toggle game on any graph.
    import random

    from benchmarks.sat_routing.hardness import toggle_numbers
    from benchmarks.sat_routing.model import RoutingInstance

    rows, cols = 8, 16
    model = RoutingModel.from_json(hypercube_grid(rows, cols))

    def parity(x: int) -> int:
        return x.bit_count() % 2

    keep_cols = [c for c in range(cols) if c & 1 == 0 and parity(c >> 1) == 0]
    keep_rows = [r for r in range(rows) if parity(r) == 0]
    rng = random.Random(0)
    for _ in range(3):
        edges = {
            (i, j)
            for i in range(len(keep_cols))
            for j in range(len(keep_rows))
            if rng.random() < 0.7
        }
        initial, target = {}, {}
        for q, (i, j) in enumerate(sorted(edges)):
            c, r = keep_cols[i], keep_rows[j]
            initial[q], target[q] = c * rows + r, (c | 1) * rows + r
        kept = set(initial.values()) | set(target.values())
        blocked = frozenset(v for v in range(len(model.locations)) if v not in kept)
        inst = RoutingInstance(model, initial, target, blocked)
        f, _, _ = toggle_numbers(edges)
        assert solve_optimal(inst, max_horizon=12).optimum == f


def test_shift_grids_join_every_pair_in_a_row():
    model = RoutingModel.from_json(shift_grid(4, 6))
    joined = {
        (min(lane.src, lane.dst), max(lane.src, lane.dst)) for lane in model.lanes
    }
    n = len(model.locations)
    assert all(
        (a, b) in joined for a in range(n) for b in range(a + 1, n) if a % 4 == b % 4
    )


@pytest.mark.parametrize("family", ["H", "S"])
def test_constructive_routers_return_valid_plans_above_the_bounds(family: str):
    from benchmarks.sat_routing.constructive import (
        family_schedules,
        route,
        route_scheduled,
        shift_counting_bound,
    )

    rows, cols = 8, 8
    model = RoutingModel.from_json(
        hypercube_grid(rows, cols) if family == "H" else shift_grid(rows, cols)
    )
    for seed in range(3):
        inst = make_instance(model, 16, 0, seed)
        target, initial = dict(inst.target), dict(inst.initial)
        bound = (
            hypercube_bus_bound(target, initial, rows, cols)
            if family == "H"
            else shift_counting_bound(inst, rows)
        )
        for plan in (
            route(inst, family, rows, cols),
            route_scheduled(
                inst, family, rows, cols, family_schedules(inst, family, rows, cols)
            ),
        ):
            assert plan is not None
            layers = [[model.lanes[li].address for li in shot] for shot in plan.shots]
            replay(inst, layers)
            assert len(plan.shots) >= bound


def test_shift_counting_bound_is_below_the_optimum():
    from benchmarks.sat_routing.constructive import shift_counting_bound

    model = RoutingModel.from_json(shift_grid(4, 6))
    for seed in range(4):
        inst = make_instance(model, 5, 0, seed)
        exact = solve_optimal(inst, max_horizon=16)
        assert exact.optimum is not None
        assert shift_counting_bound(inst, 4) <= exact.optimum
