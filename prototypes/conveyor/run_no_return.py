"""No-return conveyor routing on every case, against Gemini and palindrome.

Usage: python3 prototypes/conveyor/run_no_return.py [--cases a,b] [--quick]

Sweeps the starting layout, pure no-return vs lazy return, lookahead and
both-move options under the strict drop-off rule, then refines the best
setting with rollouts, and reruns it under the relaxed drop-off rule (reported
separately: it is a different physical assumption). Every plan is replayed by
``check_sequence``. Writes no_return.json.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

from conveyor import Grid, RoutingError
from no_return import check_sequence, run_sequence, sequence_lower_bound
from run import load_baseline

HERE = Path(__file__).resolve().parent
LAYOUTS = ["pipeline", "rows", "stack", "anneal_est", "anneal_merge", "anneal_router"]


def evaluate(grid, init, layers, **kw) -> int | None:
    try:
        plan = run_sequence(grid, init, layers, **kw)
    except RoutingError:
        return None
    check_sequence(grid, init, layers, plan)
    return sum(len(p) for p in plan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=None)
    ap.add_argument("--quick", action="store_true", help="fewer layouts/settings")
    args = ap.parse_args()
    data = json.loads((HERE / "layers.json").read_text(encoding="utf-8"))
    layouts = json.loads((HERE / "layouts.json").read_text(encoding="utf-8"))
    timing = json.loads((HERE / "baseline_time.json").read_text(encoding="utf-8"))
    pal = json.loads((HERE / "compare_layouts.json").read_text(encoding="utf-8"))
    base = load_baseline()
    t_step = timing["conveyor_step_us"]["H"]
    strict, relaxed = Grid(), Grid(strict_dropoff=False)
    names = args.cases.split(",") if args.cases else sorted(data)
    lays = ["pipeline", "anneal_merge"] if args.quick else LAYOUTS
    looks = (0.0, 0.5) if args.quick else (0.0, 0.5, 1.0)

    out: dict = {}
    for name in names:
        t0 = time.perf_counter()
        layers = [[tuple(p) for p in layer] for layer in data[name]["layers"]]
        runs: dict[str, int | None] = {}
        for lay, lazy, look, both in product(lays, (False, True), looks, (False, True)):
            init = {int(q): tuple(s) for q, s in layouts[name][lay].items()}
            key = f"{lay}|{'lazy' if lazy else 'drift'}|la={look}|both={both}"
            runs[key] = evaluate(
                strict, init, layers, lazy=lazy, lookahead=look, both=both
            )
        ok = {k: v for k, v in runs.items() if v is not None}
        best_key = min(ok, key=lambda k: (ok[k], k))
        lay, mode, la, bo = best_key.split("|")
        init = {int(q): tuple(s) for q, s in layouts[name][lay].items()}
        kw = {
            "lazy": mode == "lazy",
            "lookahead": float(la.split("=")[1]),
            "both": bo == "both=True",
        }
        piloted = evaluate(strict, init, layers, pilot=4, **kw)
        refined = {
            "strict": min(v for v in (ok[best_key], piloted) if v is not None),
            "relaxed_dropoff": evaluate(relaxed, init, layers, pilot=4, **kw),
        }
        out[name] = {
            "runs": runs,
            "best_key": best_key,
            "refined": refined,
            "lower_bound": sequence_lower_bound(layers),
        }
        print(
            f"{name:20s} best={best_key:38s} steps={ok[best_key]:4d} "
            f"+pilot={refined['strict']} relaxed={refined['relaxed_dropoff']} "
            f"LB={out[name]['lower_bound']}  ({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    (HERE / "no_return.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def gem(sid: str, name: str, key: str):
        v = timing["strategies"].get(sid, {}).get(name)
        return None if v is None else v[key]

    print()
    hdr = (
        f"{'case':20s} {'conv NR':>7s} {'relax':>5s} {'LB':>4s} {'conv pal':>8s} "
        f"{'gem RH':>6s} "
        f"{'gem LG':>6s} {'gem pal':>7s} | {'conv ms':>7s} {'gem RH ms':>9s} "
        f"{'gem LG ms':>9s} {'gem pal ms':>10s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in out.items():
        steps = r["refined"]["strict"]
        relax = r["refined"]["relaxed_dropoff"]
        pal_best = min(min(v["one"], v["both"]) for v in pal[name].values())
        cells = [
            gem("rust_receding_horizon", name, "events"),
            gem("rust_loose_goal", name, "events"),
            base[name]["pipeline_default"],
        ]
        ms = [
            gem("rust_receding_horizon", name, "time_us"),
            gem("rust_loose_goal", name, "time_us"),
            gem("pipeline_default", name, "time_us"),
        ]
        fmt = [("fail" if c is None else str(c)) for c in cells]
        fms = [("fail" if m is None else f"{m / 1e3:.1f}") for m in ms]
        print(
            f"{name:20s} {steps:7d} {relax if relax is not None else -1:5d} "
            f"{r['lower_bound']:4d} {pal_best:8d} "
            f"{fmt[0]:>6s} {fmt[1]:>6s} {fmt[2]:>7s} | {steps * t_step / 1e3:7.1f} "
            f"{fms[0]:>9s} {fms[1]:>9s} {fms[2]:>10s}"
        )


if __name__ == "__main__":
    main()
