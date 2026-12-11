"""Route every benchmark case on the conveyor grid and compare with Gemini.

Usage:
    python3 prototypes/conveyor/run.py [--layout anneal_est] [--policy joint]
        [--both] [--pilot 4] [--parity-split] [--max-tones N] [--cases a,b]

Reads the layers written by extract_layers.py and, for layouts other than
``pipeline``, the layouts written by make_layouts.py (pure Python from here
on). Baselines come from python/benchmarks/harness/latest_physical.csv and
baseline_time.json.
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
    movers_control,
    movers_local_search,
    movers_target,
    plan_local_search,
    route_targets,
    targets_for,
)
from lower_bound import layer_lower_bound

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NO_RETURN = {"rust_loose_goal", "rust_receding_horizon"}
LAYOUTS = [
    "pipeline",
    "checker",
    "rows",
    "stack",
    "anneal_est",
    "anneal_merge",
    "anneal_router",
]


def _fixed(pick):
    return lambda g, h, layer, both: (targets_for(h, layer, pick(g, h, layer)), None)


POLICIES = {
    # name -> (grid, home, layer, both) -> (targets, explicit routes)
    "control": _fixed(movers_control),
    "target": _fixed(movers_target),
    "local": _fixed(movers_local_search),
    "joint": lambda g, h, layer, both: plan_local_search(g, h, layer, both=both),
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


def case_home(grid: Grid, case: dict, layout: str, layouts: dict | None) -> dict:
    home = {int(q): tuple(s) for q, s in case["home"].items()}
    if layout == "checker":
        home = checkerboard(grid, home) or home
    elif layout != "pipeline":
        assert layouts is not None, "run make_layouts.py first"
        home = {int(q): tuple(s) for q, s in layouts[layout].items()}
    assert all(c % 2 == 0 for _, c in home.values()), "home off the even columns"
    return home


def route_case(
    grid: Grid, case: dict, home: dict, policy: str, pilot: int, both: bool
) -> dict:
    total = lb1 = lbb = both_pairs = 0
    axis_steps = {"H": 0, "V": 0}
    hist: dict[int, int] = {}
    for layer in case["layers"]:
        layer = [tuple(p) for p in layer]
        targets, routes = POLICIES[policy](grid, home, layer, both)
        steps = route_targets(grid, home, targets, routes)
        if pilot:
            steps2 = route_targets(grid, home, targets, routes, pilot=pilot)
            if len(steps2) < len(steps):
                steps = steps2
        check_layer(grid, home, layer, steps)
        n = len(steps)
        b1 = layer_lower_bound(home, layer, grid=grid)
        bb = layer_lower_bound(home, layer, allow_both=True, grid=grid)
        # Sanity: no plan may beat a valid bound for the model it was made in.
        assert n >= bb and (both or n >= b1), (layer, n, b1, bb)
        both_pairs += sum(a in targets and b in targets for a, b in layer)
        total += 2 * n  # palindrome: out and back
        lb1 += 2 * b1
        lbb += 2 * bb
        for st in steps:
            axis_steps[st.axis] += 2
        hist[n] = hist.get(n, 0) + 1
    return {
        "steps": total,
        "lb1": lb1,
        "lbb": lbb,
        "hist": hist,
        "axis": axis_steps,
        "both_pairs": both_pairs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="joint", choices=sorted(POLICIES))
    ap.add_argument("--layout", default="pipeline", choices=LAYOUTS)
    ap.add_argument("--both", action="store_true", help="let both atoms move")
    ap.add_argument(
        "--pilot", type=int, default=0, help="rollout candidates per axis per step"
    )
    ap.add_argument("--parity-split", action="store_true")
    ap.add_argument("--max-tones", type=int, default=None)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--layers", default=str(HERE / "layers.json"))
    ap.add_argument("--json", default=None, help="write per-case results here")
    args = ap.parse_args()

    grid = Grid(parity_split=args.parity_split, max_tones=args.max_tones)
    data = json.loads(Path(args.layers).read_text(encoding="utf-8"))
    lfile = HERE / "layouts.json"
    layouts = json.loads(lfile.read_text(encoding="utf-8")) if lfile.exists() else {}
    tfile = HERE / "baseline_time.json"
    timing = json.loads(tfile.read_text(encoding="utf-8")) if tfile.exists() else None
    base = load_baseline()
    wanted = args.cases.split(",") if args.cases else sorted(data)

    print(
        f"layout={args.layout} policy={args.policy} both={args.both} "
        f"pilot={args.pilot} parity_split={args.parity_split} "
        f"max_tones={args.max_tones}"
    )
    hdr = (
        f"{'case':20s} {'conv':>5s} {'LB1':>5s} {'LBb':>5s} {'gem':>5s} "
        f"{'ratio':>5s} | {'gem_ms':>7s} {'conv_ms':>7s} {'ratio':>5s} "
        f"{'convHV':>7s} {'ratio':>5s} {'both':>4s}  fwd-steps hist"
    )
    print(hdr)
    print("-" * len(hdr))
    keys = ("conv", "lb1", "lbb", "gem", "gem_ms", "u_ms", "hv_ms")
    sums = dict.fromkeys(keys, 0.0)
    out = {}
    for name in wanted:
        t0 = time.perf_counter()
        home = case_home(grid, data[name], args.layout, layouts.get(name))
        res = route_case(grid, data[name], home, args.policy, args.pilot, args.both)
        dt = time.perf_counter() - t0
        gem = base.get(name, {}).get("pipeline_default", 0)
        if timing:
            t_h = timing["conveyor_step_us"]["H"]
            t_v = timing["conveyor_step_us"]["V"]
            gem_ms = timing["cases"][name]["time_us"] / 1e3
            u_ms = res["steps"] * t_h / 1e3  # every step at the longest move
            hv_ms = (res["axis"]["H"] * t_h + res["axis"]["V"] * t_v) / 1e3
        else:
            gem_ms = u_ms = hv_ms = float("nan")
        hist = " ".join(f"{k}:{v}" for k, v in sorted(res["hist"].items()))
        print(
            f"{name:20s} {res['steps']:5d} {res['lb1']:5d} {res['lbb']:5d} "
            f"{gem:5d} {res['steps'] / gem:5.2f} | {gem_ms:7.1f} {u_ms:7.1f} "
            f"{u_ms / gem_ms:5.2f} {hv_ms:7.1f} {hv_ms / gem_ms:5.2f} "
            f"{res['both_pairs']:4d}  {hist}  ({dt:.1f}s)"
        )
        vals = (res["steps"], res["lb1"], res["lbb"], gem, gem_ms, u_ms, hv_ms)
        for k, v in zip(keys, vals):
            sums[k] += v
        out[name] = {**res, "gemini_events": gem, "gemini_ms": gem_ms, "conv_ms": u_ms}
    print("-" * len(hdr))
    print(
        f"{'total':20s} {sums['conv']:5.0f} {sums['lb1']:5.0f} {sums['lbb']:5.0f} "
        f"{sums['gem']:5.0f} {sums['conv'] / sums['gem']:5.2f} | "
        f"{sums['gem_ms']:7.1f} {sums['u_ms']:7.1f} "
        f"{sums['u_ms'] / sums['gem_ms']:5.2f} {sums['hv_ms']:7.1f} "
        f"{sums['hv_ms'] / sums['gem_ms']:5.2f}"
    )
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
