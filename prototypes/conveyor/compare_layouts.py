"""Steps per case under every layout heuristic, one-mover vs both-move.

Usage: python3 prototypes/conveyor/compare_layouts.py [--pilot 4] [--json out]

Prints total (palindrome) steps and the one-mover / both-move lower bounds for
each layout, then the best layout per case against the Gemini baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from conveyor import Grid
from run import case_home, load_baseline, route_case

HERE = Path(__file__).resolve().parent
LAYOUTS = ["pipeline", "rows", "stack", "anneal_est", "anneal_merge", "anneal_router"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=4)
    ap.add_argument("--json", default=str(HERE / "compare_layouts.json"))
    args = ap.parse_args()
    grid = Grid()
    data = json.loads((HERE / "layers.json").read_text(encoding="utf-8"))
    layouts = json.loads((HERE / "layouts.json").read_text(encoding="utf-8"))
    timing = json.loads((HERE / "baseline_time.json").read_text(encoding="utf-8"))
    base = load_baseline()
    t_h = timing["conveyor_step_us"]["H"]

    res: dict = {}
    for name in sorted(data):
        res[name] = {}
        for layout in LAYOUTS:
            if layout != "pipeline" and layout not in layouts.get(name, {}):
                continue
            home = case_home(grid, data[name], layout, layouts.get(name))
            one = route_case(grid, data[name], home, "joint", args.pilot, False)
            both = route_case(grid, data[name], home, "joint", args.pilot, True)
            res[name][layout] = {
                "one": one["steps"],
                "both": both["steps"],
                "both_pairs": both["both_pairs"],
                "lb1": one["lb1"],
                "lbb": one["lbb"],
            }

    w = 16
    print("steps one-mover / both-move [LB one / LB both]")
    print(f"{'case':20s}" + "".join(f"{lay:>{w}s}" for lay in LAYOUTS))
    for name, r in res.items():
        cells = []
        for lay in LAYOUTS:
            if lay in r:
                cells.append(f"{r[lay]['one']}/{r[lay]['both']}")
            else:
                cells.append("-")
        print(f"{name:20s}" + "".join(f"{c:>{w}s}" for c in cells))
    print(f"{'':20s}" + "".join(f"{'[LB1/LBb]':>{w}s}" for _ in LAYOUTS))
    for name, r in res.items():
        cells = [
            f"[{r[lay]['lb1']}/{r[lay]['lbb']}]" if lay in r else "-" for lay in LAYOUTS
        ]
        print(f"{name:20s}" + "".join(f"{c:>{w}s}" for c in cells))

    print()
    hdr = (
        f"{'case':20s} {'best layout':14s} {'steps':>5s} {'LB1':>5s} {'gem':>5s} "
        f"{'ratio':>5s} {'gem_ms':>7s} {'conv_ms':>7s} {'t ratio':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    tot = dict.fromkeys(("steps", "lb1", "gem", "gem_ms", "ms"), 0.0)
    for name, r in res.items():
        lay = min(r, key=lambda k: (min(r[k]["one"], r[k]["both"]), k))
        steps = min(r[lay]["one"], r[lay]["both"])
        gem = base[name]["pipeline_default"]
        gem_ms = timing["cases"][name]["time_us"] / 1e3
        ms = steps * t_h / 1e3
        print(
            f"{name:20s} {lay:14s} {steps:5d} {r[lay]['lb1']:5d} {gem:5d} "
            f"{steps / gem:5.2f} {gem_ms:7.1f} {ms:7.1f} {ms / gem_ms:7.2f}"
        )
        for k, v in zip(tot, (steps, r[lay]["lb1"], gem, gem_ms, ms)):
            tot[k] += v
    print("-" * len(hdr))
    print(
        f"{'total':20s} {'':14s} {tot['steps']:5.0f} {tot['lb1']:5.0f} "
        f"{tot['gem']:5.0f} {tot['steps'] / tot['gem']:5.2f} {tot['gem_ms']:7.1f} "
        f"{tot['ms']:7.1f} {tot['ms'] / tot['gem_ms']:7.2f}"
    )
    Path(args.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
