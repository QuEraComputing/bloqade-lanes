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
