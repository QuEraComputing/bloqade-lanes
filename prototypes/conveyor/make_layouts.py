"""Compute the home-layout heuristics for every case and cache them.

Usage: python3 prototypes/conveyor/make_layouts.py [--iters N]
    [--router-iters N] [--seeds K] [--cases a,b]
Writes layouts.json: {case: {layout_name: {qubit: [row, col]}}}.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

from conveyor import Grid
from layout import (
    Home,
    Layer,
    anneal,
    estimate_layer,
    router_layer,
    row_cluster,
    stack_components,
)

HERE = Path(__file__).resolve().parent


def layouts_for(
    grid: Grid,
    layers: list[Layer],
    pipeline: Home,
    *,
    iters: int,
    router_iters: int,
    seeds: int,
) -> tuple[dict[str, Home], str]:
    qubits = sorted(pipeline)

    def est(home: Home, layer: Layer) -> int:
        return estimate_layer(home, layer)

    def est_merge(home: Home, layer: Layer) -> int:
        return estimate_layer(home, layer, merge_rows=True)

    def rt(home: Home, layer: Layer) -> int:
        return router_layer(grid, home, layer)

    def score(home: Home) -> int:
        return sum(rt(home, layer) for layer in layers)

    def restarts(run: Callable[[int], Home]) -> Home:
        """Best of ``seeds`` annealing runs, by greedy router steps."""
        return min((run(seed) for seed in range(seeds)), key=score)

    res: dict[str, Home] = {"pipeline": pipeline}
    res["rows"] = row_cluster(grid, qubits, layers, None)
    try:
        res["stack"] = stack_components(grid, qubits, layers)
    except ValueError:
        res["stack"] = res["rows"]
    start = min(("pipeline", "rows", "stack"), key=lambda k: score(res[k]))
    est_start = res[start]
    res["anneal_est"] = restarts(
        lambda seed: anneal(
            grid, layers, est_start, est, iters=iters, seed=1 + 10 * seed
        )[0]
    )
    # Row merging rewards parked atoms off the moving columns, so this one
    # must rescore every layer on a relocation.
    merge_start = min(
        (res["anneal_est"], res["stack"]),
        key=lambda h: sum(est_merge(h, layer) for layer in layers),
    )
    res["anneal_merge"] = restarts(
        lambda seed: anneal(
            grid,
            layers,
            merge_start,
            est_merge,
            iters=iters,
            seed=3 + 10 * seed,
            occupancy_matters=True,
        )[0]
    )
    # One seed: scoring by the router makes this stage the slow one.
    res["anneal_router"], _ = anneal(
        grid,
        layers,
        min((res["anneal_est"], res["anneal_merge"]), key=score),
        rt,
        iters=router_iters,
        seed=2,
        t0=0.5,
        occupancy_matters=True,
    )
    return res, start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--router-iters", type=int, default=3000)
    ap.add_argument(
        "--seeds", type=int, default=1, help="annealing restarts; best one is kept"
    )
    ap.add_argument("--cases", default=None)
    args = ap.parse_args()

    grid = Grid()
    data = json.loads((HERE / "layers.json").read_text(encoding="utf-8"))
    out_path = HERE / "layouts.json"
    for name in args.cases.split(",") if args.cases else sorted(data):
        case = data[name]
        layers = [[tuple(p) for p in layer] for layer in case["layers"]]
        pipeline = {int(q): tuple(s) for q, s in case["home"].items()}
        t = time.perf_counter()
        res, start = layouts_for(
            grid,
            layers,
            pipeline,
            iters=args.iters,
            router_iters=args.router_iters,
            seeds=args.seeds,
        )
        summary = " ".join(
            f"{k}={sum(router_layer(grid, h, layer) for layer in layers)}"
            for k, h in res.items()
        )
        print(
            f"{name:20s} start={start:8s} {summary}  ({time.perf_counter() - t:.0f}s)",
            flush=True,
        )
        # Re-read before writing so parallel runs on other cases are kept.
        out = (
            json.loads(out_path.read_text(encoding="utf-8"))
            if out_path.exists()
            else {}
        )
        out[name] = {k: {q: list(s) for q, s in h.items()} for k, h in res.items()}
        out_path.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
