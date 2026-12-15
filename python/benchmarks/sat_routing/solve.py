"""Find the minimum number of shots by deepening the horizon of the SAT encoding.

``T* = min { T : F(T) is satisfiable }``. The search starts at the distance
lower bound ``max_q d(init_q, target_q)``: if ``F`` is satisfiable there, the
plan is optimal by that bound; otherwise the first satisfiable ``T`` is
optimal because ``F(T - 1)`` was refuted. ``F(T)`` reads "at most ``T``
shots" (idle steps are allowed), so satisfiability is monotone in ``T``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from pysat.solvers import Solver

from .encoding import Encoding, EncodingOptions, Plan
from .model import RoutingInstance


@dataclass(frozen=True)
class HorizonResult:
    """One satisfiability call: ``F(T)`` for a single horizon ``T``."""

    horizon: int
    sat: bool | None
    """``None`` when the call hit its time limit."""
    variables: int
    clauses: int
    literals: int
    encode_s: float
    solve_s: float
    conflicts: int
    decisions: int
    propagations: int
    var_families: dict[str, int] = field(repr=False)
    clause_families: dict[str, int] = field(repr=False)


@dataclass(frozen=True)
class SolveReport:
    status: str
    """``optimal``, ``unreachable`` (a target is off its atom's component),
    ``horizon_exhausted`` (refuted up to ``max_horizon``) or ``timeout``."""
    lower_bound: int | None
    optimum: int | None
    plan: Plan | None
    horizons: tuple[HorizonResult, ...]

    @property
    def total_solve_s(self) -> float:
        return sum(h.solve_s for h in self.horizons)

    @property
    def total_encode_s(self) -> float:
        return sum(h.encode_s for h in self.horizons)


def solve_horizon(
    instance: RoutingInstance,
    horizon: int,
    options: EncodingOptions | None = None,
    solver_name: str = "cadical195",
    time_limit_s: float | None = None,
) -> tuple[HorizonResult, Plan | None]:
    """Decide ``F(horizon)``; decode the plan when it is satisfiable."""
    t0 = time.perf_counter()
    enc = Encoding(instance, horizon, options or EncodingOptions())
    t1 = time.perf_counter()
    stats: dict[str, int] = {}
    plan: Plan | None = None
    with Solver(name=solver_name, bootstrap_with=enc.clauses) as solver:
        timer: threading.Timer | None = None
        if time_limit_s is not None:
            timer = threading.Timer(time_limit_s, solver.interrupt)
            timer.start()
            sat = solver.solve_limited(expect_interrupt=True)
            timer.cancel()
        else:
            sat = solver.solve()
        t2 = time.perf_counter()
        stats = dict(solver.accum_stats() or {})
        if sat:
            assignment = solver.get_model()
            assert assignment is not None
            plan = enc.decode(assignment)
    result = HorizonResult(
        horizon=horizon,
        sat=sat,
        variables=enc.num_vars,
        clauses=enc.num_clauses,
        literals=enc.literal_count,
        encode_s=t1 - t0,
        solve_s=t2 - t1,
        conflicts=int(stats.get("conflicts", 0)),
        decisions=int(stats.get("decisions", 0)),
        propagations=int(stats.get("propagations", 0)),
        var_families=dict(enc.var_families),
        clause_families=dict(enc.clause_families),
    )
    return result, plan


def solve_optimal(
    instance: RoutingInstance,
    max_horizon: int = 30,
    options: EncodingOptions | None = None,
    solver_name: str = "cadical195",
    time_limit_s: float | None = None,
) -> SolveReport:
    """Minimum-shot plan by horizon deepening from the distance lower bound."""
    lb = instance.lower_bound()
    if lb is None:
        return SolveReport("unreachable", None, None, None, ())
    results: list[HorizonResult] = []
    for horizon in range(lb, max_horizon + 1):
        result, plan = solve_horizon(
            instance, horizon, options, solver_name, time_limit_s
        )
        results.append(result)
        if result.sat is None:
            return SolveReport("timeout", lb, None, None, tuple(results))
        if result.sat:
            assert plan is not None
            return SolveReport("optimal", lb, len(plan.shots), plan, tuple(results))
    return SolveReport("horizon_exhausted", lb, None, None, tuple(results))
