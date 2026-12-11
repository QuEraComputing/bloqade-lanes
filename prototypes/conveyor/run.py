"""Route every benchmark case on the conveyor grid and compare with Gemini.

Usage:
    python3 prototypes/conveyor/run.py [--policy local] [--parity-split]
        [--max-tones N] [--cases a,b] [--layers layers.json]

Reads the layers written by extract_layers.py (pure Python from here on).
Baselines come from python/benchmarks/harness/latest_physical.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from conveyor import (
    Grid,
    check_layer,
    count_steps,
    movers_control,
    movers_local_search,
    movers_target,
    plan_local_search,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NO_RETURN = {"rust_loose_goal", "rust_receding_horizon"}
POLICIES = {
    # name -> (grid, home, layer) -> (movers, explicit routes)
    "control": lambda g, h, layer: (movers_control(g, h, layer), None),
    "target": lambda g, h, layer: (movers_target(g, h, layer), None),
    "local": lambda g, h, layer: (movers_local_search(g, h, layer), None),
    "joint": lambda g, h, layer: plan_local_search(g, h, layer),
}


def load_baseline() -> dict[str, dict[str, int]]:
    path = ROOT / "python/benchmarks/harness/latest_physical.csv"
    out: dict[str, dict[str, int]] = {}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        if row["success"] != "True":
            continue
        out.setdefault(row["case_id"], {})[row["strategy_id"]] = int(
            row["move_count_events"]
        )
    return out


def checkerboard(grid: Grid, home: dict[int, tuple]) -> dict[int, tuple] | None:
    """Re-seat qubits on a checkerboard of home sites, keeping their order.

    Row r keeps the even columns c with (c // 2 + r) even, so vertically
    adjacent home sites are never both used: a step spanning two rows of
    opposite parity finds the other row's crossings empty. Holds 40 qubits on
    the 32x5 grid; returns None when the case is larger.
    """
    sites = [
        (r, c)
        for r in range(grid.rows)
        for c in range(0, grid.cols, 2)
        if (c // 2 + r) % 2 == 0
    ]
    if len(home) > len(sites):
        return None
    order = sorted(home, key=lambda q: home[q])
    return {q: sites[i] for i, q in enumerate(order)}


def route_case(
    grid: Grid, case: dict, policy: str, pilot: int = 0, layout: str = "pipeline"
) -> dict:
    home = {int(q): tuple(s) for q, s in case["home"].items()}
    if layout == "checker":
        home = checkerboard(grid, home) or home
    assert all(c % 2 == 0 for _, c in home.values()), "home off the even columns"
    total = lb = 0
    axis_steps = {"H": 0, "V": 0}
    hist: dict[int, int] = {}
    for layer in case["layers"]:
        layer = [tuple(p) for p in layer]
        movers, routes = POLICIES[policy](grid, home, layer)
        n, steps = count_steps(grid, home, layer, movers, routes)
        if pilot:
            n2, steps2 = count_steps(grid, home, layer, movers, routes, pilot=pilot)
            if n2 < n:
                n, steps = n2, steps2
        check_layer(grid, home, layer, steps)
        total += 2 * n  # palindrome: out and back
        for st in steps:
            axis_steps[st.axis] += 2
        hist[n] = hist.get(n, 0) + 1
        cross_row = any(home[a][0] != home[b][0] for a, b in layer)
        lb += 2 * (1 + cross_row)
    return {"steps": total, "lower_bound": lb, "hist": hist, "axis": axis_steps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="local", choices=sorted(POLICIES))
    ap.add_argument("--parity-split", action="store_true")
    ap.add_argument("--max-tones", type=int, default=None)
    ap.add_argument(
        "--pilot", type=int, default=0, help="rollout candidates per axis per step"
    )
    ap.add_argument("--cases", default=None)
    ap.add_argument("--layout", default="pipeline", choices=["pipeline", "checker"])
    ap.add_argument("--layers", default=str(HERE / "layers.json"))
    args = ap.parse_args()

    grid = Grid(parity_split=args.parity_split, max_tones=args.max_tones)
    data = json.loads(Path(args.layers).read_text(encoding="utf-8"))
    base = load_baseline()
    wanted = args.cases.split(",") if args.cases else sorted(data)

    print(
        f"policy={args.policy} pilot={args.pilot} parity_split={args.parity_split} "
        f"max_tones={args.max_tones}"
    )
    tfile = HERE / "baseline_time.json"
    timing = json.loads(tfile.read_text(encoding="utf-8")) if tfile.exists() else None
    hdr = (
        f"{'case':20s} {'layers':>6s} {'conv':>5s} {'LB':>5s} {'gem':>5s} "
        f"{'gemBest':>7s} {'steps':>5s} | {'gem_ms':>7s} {'convU_ms':>8s} "
        f"{'t':>5s} {'convHV_ms':>9s} {'t':>5s}  fwd-steps hist"
    )
    print(hdr)
    print("-" * len(hdr))
    sums = dict.fromkeys(("conv", "lb", "gem", "best", "gem_ms", "u_ms", "hv_ms"), 0.0)
    for name in wanted:
        t0 = time.perf_counter()
        res = route_case(grid, data[name], args.policy, args.pilot, args.layout)
        dt = time.perf_counter() - t0
        b = base.get(name, {})
        gem = b.get("pipeline_default", 0)
        # Palindrome rows only: the no-return family skips the trip home.
        pal = {k: v for k, v in b.items() if k not in NO_RETURN}
        best = min(pal.values()) if pal else 0
        hist = " ".join(f"{k}:{v}" for k, v in sorted(res["hist"].items()))
        if timing:
            t_h = timing["conveyor_step_us"]["H"]
            t_v = timing["conveyor_step_us"]["V"]
            gem_ms = timing["cases"][name]["time_us"] / 1e3
            u_ms = res["steps"] * t_h / 1e3  # every step at the longest move
            hv_ms = (res["axis"]["H"] * t_h + res["axis"]["V"] * t_v) / 1e3
        else:
            gem_ms = u_ms = hv_ms = float("nan")
        print(
            f"{name:20s} {len(data[name]['layers']):6d} {res['steps']:5d} "
            f"{res['lower_bound']:5d} {gem:5d} {best:7d} "
            f"{res['steps'] / gem:5.2f} | {gem_ms:7.1f} {u_ms:8.1f} "
            f"{u_ms / gem_ms:5.2f} {hv_ms:9.1f} {hv_ms / gem_ms:5.2f}  {hist}"
            f"  ({dt:.1f}s)"
        )
        for k, v in zip(
            sums, (res["steps"], res["lower_bound"], gem, best, gem_ms, u_ms, hv_ms)
        ):
            sums[k] += v
    print("-" * len(hdr))
    print(
        f"{'total':20s} {'':6s} {sums['conv']:5.0f} {sums['lb']:5.0f} "
        f"{sums['gem']:5.0f} {sums['best']:7.0f} {sums['conv'] / sums['gem']:5.2f} | "
        f"{sums['gem_ms']:7.1f} {sums['u_ms']:8.1f} "
        f"{sums['u_ms'] / sums['gem_ms']:5.2f} {sums['hv_ms']:9.1f} "
        f"{sums['hv_ms'] / sums['gem_ms']:5.2f}"
    )


if __name__ == "__main__":
    main()
