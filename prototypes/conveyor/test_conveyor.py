"""Sanity tests for the conveyor prototype: python3 -m pytest prototypes/conveyor"""

import json
from pathlib import Path

import pytest
from conveyor import (
    Grid,
    LayerRouter,
    Step,
    check_layer,
    plan_local_search,
    route_targets,
    step_violation,
)
from exact import min_steps, paired
from lower_bound import layer_lower_bound

G = Grid(rows=3, cols=8)


def occ_of(home):
    return {s: q for q, s in home.items()}


def test_step_rules():
    home = {0: (0, 0), 1: (0, 2), 2: (1, 0), 3: (1, 4)}
    occ = occ_of(home)
    # Non-rigid shift in one row: tones 0->1 and 2->5 keep their order.
    assert (
        step_violation(G, occ, "H", [(0, (0, 0), (0, 1)), (1, (0, 2), (0, 5))]) is None
    )
    # Crossing tones.
    assert "cross" in step_violation(
        G, occ, "H", [(0, (0, 0), (0, 3)), (1, (0, 2), (0, 1))]
    )
    # Rows 0 and 1 with tone 0: q2 at (1, 0) must ride along, but is left out.
    assert "stowaway" in step_violation(
        G, occ, "H", [(0, (0, 0), (0, 1)), (3, (1, 4), (1, 5))]
    )
    # A single-row step only touches its own row: q2 below tone 2 is unaffected.
    assert step_violation(G, occ, "H", [(1, (0, 2), (0, 3))]) is None
    # Landing on a parked atom.
    assert "drop-off" in step_violation(G, occ, "H", [(0, (0, 0), (0, 2))])
    # Same source tone sent to two destinations.
    assert "two places" in step_violation(
        G, occ, "H", [(0, (0, 0), (0, 1)), (2, (1, 0), (1, 3))]
    )


def test_checker_rejects_irreversible_step():
    # q0 moves (0,0)->(0,3) in a step that also picks up row 1 at tone 0
    # (empty), whose drop-off (1,3) holds q1: the return would grab q1.
    home = {0: (0, 0), 1: (1, 3), 2: (1, 6)}
    occ = occ_of(home)
    moves = [(0, (0, 0), (0, 3)), (2, (1, 6), (1, 7))]
    assert "drop-off" in step_violation(G, occ, "H", moves)


def test_router_solves_and_checks_random_layers():
    import random

    rng = random.Random(7)
    grid = Grid()
    for _ in range(40):
        sites = rng.sample([(r, c) for r in range(5) for c in range(0, 32, 2)], 24)
        home = dict(enumerate(sites))
        qs = list(home)
        rng.shuffle(qs)
        layer = [(qs[i], qs[i + 1]) for i in range(0, rng.randrange(2, 20, 2), 2)]
        for both in (False, True):
            targets, routes = plan_local_search(grid, home, layer, rounds=1, both=both)
            steps = route_targets(grid, home, targets, routes, pilot=2)
            check_layer(grid, home, layer, steps)
            bound = layer_lower_bound(home, layer, allow_both=both, grid=grid)
            assert len(steps) >= bound


def test_check_layer_catches_wrong_plan():
    home = {0: (0, 0), 1: (0, 4)}
    bad = [Step("H", ((0, (0, 0), (0, 3)),))]  # lands next to nothing
    with pytest.raises(AssertionError):
        check_layer(Grid(), home, [(0, 1)], bad)


@pytest.mark.skipif(
    not (Path(__file__).parent / "layers.json").exists(), reason="no layers.json"
)
def test_benchmark_layers_route():
    data = json.loads((Path(__file__).parent / "layers.json").read_text())
    grid = Grid()
    case = data["steane_physical_35"]
    home = {int(q): tuple(s) for q, s in case["home"].items()}
    for layer in case["layers"]:
        layer = [tuple(p) for p in layer]
        router = LayerRouter(
            grid, home, {a: (home[b][0], home[b][1] ^ 1) for a, b in layer}
        )
        check_layer(grid, home, layer, router.run())


def test_bounds_never_exceed_exhaustive_optimum():
    """Both bounds against breadth-first search on tiny grids."""
    import random
    from itertools import product

    rng = random.Random(11)
    grid = Grid(rows=3, cols=6)
    sites = [(r, c) for r in range(3) for c in (0, 2, 4)]
    tight = 0
    for _ in range(40):
        home = dict(enumerate(rng.sample(sites, rng.randint(4, 7))))
        qs = list(home)
        rng.shuffle(qs)
        layer = [(qs[0], qs[1]), (qs[2], qs[3])][: rng.choice([1, 2])]
        goal = paired(layer)
        one = min(
            o
            for sel in product(*layer)
            if (o := min_steps(grid, home, list(sel), goal)) is not None
        )
        anyone = min_steps(grid, home, [q for p in layer for q in p], goal)
        assert anyone is not None and anyone <= one
        lb1 = layer_lower_bound(home, layer, grid=grid)
        assert lb1 <= one
        assert layer_lower_bound(home, layer, allow_both=True, grid=grid) <= anyone
        tight += lb1 == one
    assert tight >= 30  # the one-mover bound is usually exact here
