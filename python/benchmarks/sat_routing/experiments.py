"""Scaling experiments for the SAT routing formulation.

Run one study at a time; each writes ``<out>/<study>_instances.csv`` (one row
per instance) and ``<out>/<study>_calls.csv`` (one row per SAT call)::

    python -m benchmarks.sat_routing.experiments density --out /tmp/sat
    python -m benchmarks.sat_routing.experiments constraints --out /tmp/sat
    python -m benchmarks.sat_routing.experiments ablation --out /tmp/sat
    python -m benchmarks.sat_routing.experiments archs --out /tmp/sat
    python -m benchmarks.sat_routing.experiments explicit --out /tmp/sat

Instances are random: ``n`` atoms on distinct random locations, each with a
distinct random target (targets may sit where other atoms start), plus
optional blocked sites. Everything except wall time is deterministic per seed.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .encoding import EncodingOptions
from .model import RoutingInstance, RoutingModel
from .oracle import bfs_optimum
from .replay import replay
from .solve import solve_optimal

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "python" / "tests" / "fixtures" / "arch"
GEMINI = ROOT / "python" / "bloqade" / "lanes" / "arch" / "gemini"

ARCHS: dict[str, Path] = {
    "1x4_s3": FIXTURES / "gate_1x4_s3_hypercube_all_to_all.json",
    "2x2_s4": FIXTURES / "gate_2x2_s4_hypercube_hypercube.json",
    "4x2_s2": FIXTURES / "gate_4x2_s2_hypercube_hypercube.json",
    "1x4_s5": FIXTURES / "gate_1x4_s5_hypercube_all_to_all.json",
    "gemini_logical": GEMINI / "logical" / "_logical_spec.json",
    "1x4_s7": FIXTURES / "gate_1x4_s7_hypercube_all_to_all.json",
    "4x2_s4": FIXTURES / "gate_4x2_s4_hypercube_hypercube.json",
    "1x2_s16": FIXTURES / "gate_1x2_s16_diagonal_hypercube.json",
    "1x4_s10": FIXTURES / "gate_1x4_s10_hypercube_all_to_all.json",
    "1x8_s10": FIXTURES / "gate_1x8_s10_hypercube_all_to_all.json",
    "4x2_s16": FIXTURES / "gate_4x2_s16_diagonal_hypercube.json",
    "gemini_physical": GEMINI / "physical" / "_physical_spec.json",
}


@dataclass(frozen=True)
class Job:
    study: str
    arch: str
    atoms: int
    seed: int
    blocked: int = 0
    capacity: tuple[int, int] | None = None
    options: EncodingOptions = field(default_factory=EncodingOptions)
    variant: str = "default"
    solver: str = "cadical195"
    time_limit_s: float | None = 60.0
    budget_s: float | None = 180.0
    max_horizon: int = 40
    heuristics: bool = False
    bfs: bool = False
    bfs_max_states: int = 30_000
    kind: str = "random"
    bus: bool = False
    """Also record the bus-schedule lower bound (fixed-target instances)."""
    bus_hint: bool = False
    """Start horizon deepening at the bus-schedule bound."""
    """``random`` or ``cz_staging`` (see :func:`make_cz_staging_instance`)."""


def make_instance(
    model: RoutingModel, atoms: int, blocked: int, seed: int
) -> RoutingInstance:
    rng = random.Random(seed)
    nloc = len(model.locations)
    picks = rng.sample(range(nloc), atoms + blocked)
    starts, walls = picks[:atoms], frozenset(picks[atoms:])
    free = [v for v in range(nloc) if v not in walls]
    goals = rng.sample(free, atoms)
    return RoutingInstance(
        model, dict(enumerate(starts)), dict(enumerate(goals)), walls
    )


def make_cz_staging_instance(
    model: RoutingModel, atoms: int, seed: int
) -> RoutingInstance:
    """A CZ-staging step: atoms on home sites, paired up; in each pair one atom
    moves next to the other (its entangling partner site), the other stays.

    This is the shape of the routing problems CZ placement hands the router.
    ``atoms`` must be even.
    """
    rng = random.Random(seed)
    arch = model.arch
    home = [v for v, loc in enumerate(model.locations) if arch.is_home_position(loc)]
    picks = rng.sample(home, atoms)
    initial = dict(enumerate(picks))
    target = dict(initial)
    for q in range(0, atoms, 2):
        partner = arch.get_cz_partner(model.locations[picks[q + 1]])
        assert partner is not None
        target[q] = model.index_of(partner)
    return RoutingInstance(model, initial, target)


def make_cz_placement_instance(
    model: RoutingModel, atoms: int, seed: int, paired: int | None = None
) -> RoutingInstance:
    """The CZ-staging start and pairs, with the placement left free.

    ``paired`` atoms (default: all) form consecutive pairs; the rest are
    spectators. Each pair may end in any slot, in either order.
    """
    base = make_cz_staging_instance(model, atoms, seed)
    paired = atoms if paired is None else paired
    pairs = tuple((q, q + 1) for q in range(0, paired, 2))
    return RoutingInstance(model, dict(base.initial), {}, base.blocked, pairs)


def _placement_rows(inst: RoutingInstance) -> dict[str, Any]:
    """Shots and time of the existing CZ placement strategies on the same stage."""
    from bloqade.lanes.bytecode._native import (
        LooseGoalCzPlacement,
        MoveSearch,
        NoHomeCzPlacement,
        SearchEngine,
        SingleHeuristicCzPlacement,
        SolveStatus,
        TargetSolver,
    )

    from .replay import PlanError

    model = inst.model
    engine = SearchEngine.from_arch_spec(model.arch)
    initial = {q: model.locations[v] for q, v in inst.initial.items()}
    blocked = [model.locations[v] for v in sorted(inst.blocked)]
    pairs = list(inst.pairs)
    placements: dict[str, Any] = {
        "loose_goal": LooseGoalCzPlacement(engine, MoveSearch.entropy()),
        "single_heuristic": SingleHeuristicCzPlacement(
            TargetSolver(engine, MoveSearch.entropy())
        ),
        "nohome": NoHomeCzPlacement(engine, MoveSearch.entropy()),
    }
    out: dict[str, Any] = {}
    for name, placement in placements.items():
        t0 = time.perf_counter()
        result = placement.place(initial, pairs, blocked, max_expansions=20_000).result
        out[f"{name}_s"] = round(time.perf_counter() - t0, 4)
        shots: Any = ""
        if result.status == SolveStatus.SOLVED:
            try:
                replay(inst, result.move_layers)
                shots = len(result.move_layers)
            except PlanError:
                shots = "invalid"
        out[f"{name}_shots"] = shots
    return out


def _heuristic_rows(inst: RoutingInstance) -> dict[str, Any]:
    """Shots and time of the existing search strategies on the same instance."""
    from bloqade.lanes.bytecode._native import (
        MoveSearch,
        SearchEngine,
        SolveStatus,
        TargetSolver,
    )

    model = inst.model
    engine = SearchEngine.from_arch_spec(model.arch)
    initial = {q: model.locations[v] for q, v in inst.initial.items()}
    target = {q: model.locations[v] for q, v in inst.target.items()}
    blocked = [model.locations[v] for v in sorted(inst.blocked)]
    out: dict[str, Any] = {}
    searches: dict[str, Callable[[], Any]] = {
        "entropy": MoveSearch.entropy,
        "astar": MoveSearch.astar,
        "ids": MoveSearch.ids,
    }
    for name, factory in searches.items():
        t0 = time.perf_counter()
        result = TargetSolver(engine, factory()).solve(
            initial, target, blocked, max_expansions=20_000
        )
        dt = time.perf_counter() - t0
        solved = result.status == SolveStatus.SOLVED
        if solved:
            replay(inst, result.move_layers)
        out[f"{name}_shots"] = len(result.move_layers) if solved else ""
        out[f"{name}_s"] = round(dt, 4)
    return out


def arch_text(name: str) -> str:
    """ArchSpec JSON for a bundled name or a family name such as ``H8x8``."""
    from .families import family_json, parse_family

    if parse_family(name) is not None:
        return family_json(name)
    return ARCHS[name].read_text()


def make_random_pairs_instance(
    model: RoutingModel, atoms: int, seed: int
) -> RoutingInstance:
    """Atoms on random distinct locations, paired consecutively, placement free."""
    rng = random.Random(seed)
    starts = rng.sample(range(len(model.locations)), atoms)
    pairs = tuple((q, q + 1) for q in range(0, atoms - 1, 2))
    return RoutingInstance(model, dict(enumerate(starts)), {}, frozenset(), pairs)


def _bus_bound(job: Job, inst: RoutingInstance) -> dict[str, Any]:
    from .families import hypercube_bus_bound, parse_family
    from .relaxation import bus_schedule_bound

    if not inst.target or inst.pairs:
        return {}
    family = parse_family(job.arch)
    if family is not None and family[0] == "H":
        value = hypercube_bus_bound(
            dict(inst.target), dict(inst.initial), family[1], family[2]
        )
        return {"bus_bound": value, "bus_status": "closed_form"}
    bound = bus_schedule_bound(inst, time_limit_s=60)
    return {"bus_bound": bound.value, "bus_status": bound.status}


def run_job(job: Job) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model = RoutingModel.from_json(arch_text(job.arch), job.capacity)
    if job.kind == "cz_staging":
        inst = make_cz_staging_instance(model, job.atoms, job.seed)
    elif job.kind == "cz_free":
        inst = make_cz_placement_instance(model, job.atoms, job.seed)
    elif job.kind == "cz_free_half":
        inst = make_cz_placement_instance(
            model, job.atoms, job.seed, paired=2 * (job.atoms // 4)
        )
    elif job.kind == "pairs_random":
        inst = make_random_pairs_instance(model, job.atoms, job.seed)
    else:
        inst = make_instance(model, job.atoms, job.blocked, job.seed)
    bus = _bus_bound(job, inst) if job.bus else {}
    hint = bus.get("bus_bound") if job.bus_hint else None
    t0 = time.perf_counter()
    report = solve_optimal(
        inst,
        max_horizon=job.max_horizon,
        options=job.options,
        solver_name=job.solver,
        time_limit_s=job.time_limit_s,
        budget_s=job.budget_s,
        lower_bound_hint=hint,
    )
    wall = time.perf_counter() - t0
    if report.plan is not None:
        replay(inst, report.plan.lane_addresses(model.lanes))
    size = model.summary()
    base: dict[str, Any] = {
        "study": job.study,
        "arch": job.arch,
        "variant": job.variant,
        "kind": job.kind,
        "solver": job.solver,
        "capacity": "x".join(map(str, job.capacity)) if job.capacity else "none",
        "locations": size["locations"],
        "lanes": size["lanes"],
        "groups": size["groups"],
        "atoms": job.atoms,
        "blocked": job.blocked,
        "seed": job.seed,
    }
    calls = [
        {
            **base,
            "horizon": h.horizon,
            "sat": h.sat,
            "variables": h.variables,
            "clauses": h.clauses,
            "literals": h.literals,
            "encode_s": round(h.encode_s, 5),
            "solve_s": round(h.solve_s, 5),
            "conflicts": h.conflicts,
            "decisions": h.decisions,
            "propagations": h.propagations,
            **{f"v_{k}": n for k, n in sorted(h.var_families.items())},
            **{f"c_{k}": n for k, n in sorted(h.clause_families.items())},
        }
        for h in report.horizons
    ]
    proven = [h.horizon + 1 for h in report.horizons if h.sat is False]
    if report.lower_bound is not None:
        proven.append(report.lower_bound)
    last_unsat = [h for h in report.horizons if h.sat is False]
    last_sat = [h for h in report.horizons if h.sat]
    row: dict[str, Any] = {
        **base,
        "status": report.status,
        "lower_bound": report.lower_bound,
        "distance_bound": inst.lower_bound(),
        "proven_lb": max(proven) if proven else "",
        "optimum": report.optimum,
        "gap": (
            report.optimum - report.lower_bound
            if report.optimum is not None and report.lower_bound is not None
            else ""
        ),
        "calls": len(report.horizons),
        "total_conflicts": sum(h.conflicts for h in report.horizons),
        "total_solve_s": round(report.total_solve_s, 5),
        "total_encode_s": round(report.total_encode_s, 5),
        "wall_s": round(wall, 5),
        "proof_unsat_s": round(last_unsat[-1].solve_s, 5) if last_unsat else "",
        "proof_unsat_conflicts": last_unsat[-1].conflicts if last_unsat else "",
        "final_sat_s": round(last_sat[-1].solve_s, 5) if last_sat else "",
        "final_variables": report.horizons[-1].variables if report.horizons else "",
        "final_clauses": report.horizons[-1].clauses if report.horizons else "",
    }
    if report.plan is not None and report.plan.shots:
        shots = report.plan.shots
        row.update(
            movers_per_shot=round(sum(sh.movers for sh in shots) / len(shots), 3),
            parallel_shots=round(sum(sh.movers > 1 for sh in shots) / len(shots), 3),
            rect_2d_shots=round(
                sum(len(sh.cols) > 1 and len(sh.rows) > 1 for sh in shots) / len(shots),
                3,
            ),
            conveyor_shots=round(
                sum(
                    any(
                        model.lanes[li].dst in set(report.plan.states[t].values())
                        for li in sh.lanes
                    )
                    for t, sh in enumerate(shots)
                )
                / len(shots),
                3,
            ),
        )
    row.update(bus)
    if job.heuristics:
        row.update(_placement_rows(inst) if inst.pairs else _heuristic_rows(inst))
    if job.bfs:
        t1 = time.perf_counter()
        oracle = bfs_optimum(
            inst, max_depth=job.max_horizon, max_states=job.bfs_max_states
        )
        row.update(
            bfs_complete=oracle.complete,
            bfs_optimum=oracle.optimum if oracle.complete else "",
            bfs_states=oracle.states_seen,
            bfs_branching=round(oracle.mean_branching, 2),
            bfs_s=round(time.perf_counter() - t1, 4),
        )
        if oracle.complete:
            assert oracle.optimum == report.optimum, (job, oracle, report.optimum)
    return row, calls


# ── studies ──────────────────────────────────────────────────────


def density_jobs(seeds: int) -> Iterator[Job]:
    for arch, max_atoms in (("2x2_s4", 12), ("4x2_s4", 16)):
        for atoms in range(1, max_atoms + 1):
            for seed in range(seeds):
                yield Job("density", arch, atoms, seed)


def constraint_jobs(seeds: int) -> Iterator[Job]:
    caps: list[tuple[int, int] | None] = [None, (4, 2), (2, 2), (2, 1), (1, 1)]
    for cap in caps:
        for blocked in (0, 4, 8):
            for seed in range(seeds):
                yield Job("constraints", "4x2_s4", 6, seed, blocked, cap)


def ablation_jobs(seeds: int) -> Iterator[Job]:
    variants: dict[str, EncodingOptions] = {
        "default": EncodingOptions(),
        "no_distance_pruning": EncodingOptions(distance_pruning=False),
        "no_tight_tones": EncodingOptions(tight_tones=False),
        "no_idle_order": EncodingOptions(idle_at_end=False),
        "location_amo": EncodingOptions(location_amo=True),
    }
    for arch, atoms in (("2x2_s4", 6), ("4x2_s4", 7)):
        for name, options in variants.items():
            for seed in range(seeds):
                yield Job("ablation", arch, atoms, seed, options=options, variant=name)
        for solver in ("glucose4", "minisat22"):
            for seed in range(seeds):
                yield Job("ablation", arch, atoms, seed, variant=solver, solver=solver)


def arch_jobs(seeds: int) -> Iterator[Job]:
    for arch, path in ARCHS.items():
        model = RoutingModel.from_json(path.read_text())
        atoms = max(2, len(model.locations) // 4)
        for seed in range(seeds):
            yield Job("archs", arch, atoms, seed, heuristics=True)


def explicit_jobs(seeds: int) -> Iterator[Job]:
    for arch, atom_counts in (("1x4_s3", (2, 3, 4, 5)), ("4x2_s2", (2, 3, 4, 5))):
        for atoms in atom_counts:
            for seed in range(seeds):
                yield Job("explicit", arch, atoms, seed, bfs=True)


def gemini_jobs(seeds: int) -> Iterator[Job]:
    """The fixed Gemini physical spec (160 sites) at fillings up to 20%."""
    for kind in ("cz_staging", "random"):
        for atoms in (4, 8, 12, 16, 24, 32):
            for seed in range(seeds):
                yield Job(
                    "gemini",
                    "gemini_physical",
                    atoms,
                    seed,
                    kind=kind,
                    heuristics=True,
                    budget_s=120.0,
                )


def gemini_placement_jobs(seeds: int) -> Iterator[Job]:
    """Joint placement and routing on the Gemini physical spec."""
    for kind in ("cz_free", "cz_free_half"):
        for atoms in (4, 8, 12, 16, 24, 32):
            for seed in range(seeds):
                yield Job(
                    "gemini_placement",
                    "gemini_physical",
                    atoms,
                    seed,
                    kind=kind,
                    heuristics=True,
                    budget_s=120.0,
                )


FAMILY_SIZES: dict[str, tuple[tuple[int, int], ...]] = {
    "H": ((4, 4), (4, 8), (8, 8), (8, 16)),
    "S": ((4, 4), (4, 6), (6, 6), (6, 8), (8, 8)),
}


def family_jobs(seeds: int) -> Iterator[Job]:
    """Families H and S: routing at fill 1/8 and 1/4, placement at fill 1/4."""
    for family, sizes in FAMILY_SIZES.items():
        for rows, cols in sizes:
            n = rows * cols
            for kind, atoms in (
                ("random", max(2, n // 8)),
                ("random", max(2, n // 4)),
                ("pairs_random", max(2, 2 * (n // 8))),
            ):
                for seed in range(seeds):
                    yield Job(
                        "families",
                        f"{family}{rows}x{cols}",
                        atoms,
                        seed,
                        kind=kind,
                        bus=kind == "random",
                        bus_hint=kind == "random",
                        heuristics=kind == "random",
                        budget_s=120.0,
                    )


STUDIES: dict[str, Callable[[int], Iterable[Job]]] = {
    "density": density_jobs,
    "constraints": constraint_jobs,
    "ablation": ablation_jobs,
    "archs": arch_jobs,
    "explicit": explicit_jobs,
    "gemini": gemini_jobs,
    "gemini_placement": gemini_placement_jobs,
    "families": family_jobs,
}


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=sorted(STUDIES))
    parser.add_argument("--out", type=Path, default=Path("sat_results"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = list(STUDIES[args.study](args.seeds))
    rows: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (row, job_calls) in enumerate(pool.map(run_job, jobs), 1):
            rows.append(row)
            calls.extend(job_calls)
            print(
                f"[{i}/{len(jobs)}] {row['arch']} {row['kind']} cap={row['capacity']} "
                f"n={row['atoms']} b={row['blocked']} seed={row['seed']}: "
                f"{row['status']} T*={row['optimum']} lb={row['lower_bound']} "
                f"solve={row['total_solve_s']}s",
                flush=True,
            )
    _write(args.out / f"{args.study}_instances.csv", rows)
    _write(args.out / f"{args.study}_calls.csv", calls)


if __name__ == "__main__":
    main()
