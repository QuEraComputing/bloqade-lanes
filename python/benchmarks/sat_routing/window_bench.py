"""Exact re-solving of short windows cut from heuristic plans on Gemini.

Run: ``python -m benchmarks.sat_routing.window_bench out.csv``. Each window
re-solves ``S_i -> S_{i+w}`` of an entropy plan with fixed boundary states,
either with every atom movable or with the atoms that do not move frozen as
blocked sites. Results: ``results/window_bench.csv``, note §5.9.
"""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from benchmarks.sat_routing.experiments import (
    ARCHS,
    make_cz_staging_instance,
    make_instance,
)
from benchmarks.sat_routing.model import RoutingInstance, RoutingModel
from benchmarks.sat_routing.replay import replay
from benchmarks.sat_routing.solve import solve_optimal

SPEC = ARCHS["gemini_physical"].read_text()


def source_plan(kind, n, seed):
    from bloqade.lanes.bytecode._native import (
        MoveSearch,
        SearchEngine,
        SolveStatus,
        TargetSolver,
    )

    model = RoutingModel.from_json(SPEC)
    inst = (
        make_cz_staging_instance(model, n, seed)
        if kind == "cz"
        else make_instance(model, n, 0, seed)
    )
    engine = SearchEngine.from_arch_spec(model.arch)
    res = TargetSolver(engine, MoveSearch.entropy()).solve(
        {q: model.locations[v] for q, v in inst.initial.items()},
        {q: model.locations[v] for q, v in inst.target.items()},
        [],
        max_expansions=50_000,
    )
    if res.status != SolveStatus.SOLVED:
        return None
    states = replay(inst, res.move_layers)
    return states


def window_job(args):
    kind, n, seed, start, w, variant = args
    states = source_plan(kind, n, seed)
    if states is None or start + w >= len(states):
        return None
    model = RoutingModel.from_json(SPEC)
    a, b = states[start], states[start + w]
    movers = [
        q
        for q in a
        if a[q] != b[q]
        or any(states[t][q] != a[q] for t in range(start, start + w + 1))
    ]
    if variant == "frozen":
        initial = {q: a[q] for q in movers}
        target = {q: b[q] for q in movers}
        blocked = frozenset(a[q] for q in a if q not in movers)
    else:
        initial, target, blocked = dict(a), dict(b), frozenset()
    inst = RoutingInstance(model, initial, target, blocked)
    t0 = time.perf_counter()
    rep = solve_optimal(inst, max_horizon=w, time_limit_s=60, budget_s=120)
    dt = time.perf_counter() - t0
    if rep.plan is not None:
        replay(inst, rep.plan.lane_addresses(model.lanes))
    last = rep.horizons[-1] if rep.horizons else None
    return {
        "kind": kind,
        "atoms": n,
        "seed": seed,
        "start": start,
        "window": w,
        "variant": variant,
        "window_atoms": len(initial),
        "movers": len(movers),
        "status": rep.status,
        "lb": rep.lower_bound,
        "best": rep.optimum,
        "saved": (w - rep.optimum) if rep.optimum is not None else "",
        "time_s": round(dt, 3),
        "calls": len(rep.horizons),
        "variables": last.variables if last else "",
        "clauses": last.clauses if last else "",
    }


if __name__ == "__main__":
    jobs = []
    for kind, n in [
        ("random", 16),
        ("random", 32),
        ("random", 48),
        ("cz", 48),
        ("cz", 64),
        ("cz", 80),
    ]:
        for w in (3, 5, 8):
            for start in (0, 6, 12):
                for variant in ("all", "frozen"):
                    jobs.append((kind, n, 0, start, w, variant))
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(window_job, jobs):
            if r is None:
                continue
            rows.append(r)
            print(
                {
                    k: r[k]
                    for k in (
                        "kind",
                        "atoms",
                        "window",
                        "start",
                        "variant",
                        "window_atoms",
                        "movers",
                        "status",
                        "best",
                        "saved",
                        "time_s",
                        "clauses",
                    )
                },
                flush=True,
            )
    with open(
        sys.argv[1] if len(sys.argv) > 1 else "window_bench.csv", "w", newline=""
    ) as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
