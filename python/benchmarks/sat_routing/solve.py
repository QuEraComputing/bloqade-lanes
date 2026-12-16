"""Find the minimum number of shots by deepening the horizon of the SAT encoding.

``T* = min { T : F(T) is satisfiable }``. The search starts at the distance
lower bound ``max_q d(init_q, target_q)``: if ``F`` is satisfiable there, the
plan is optimal by that bound; otherwise the first satisfiable ``T`` is
optimal because ``F(T - 1)`` was refuted. ``F(T)`` reads "at most ``T``
shots" (idle steps are allowed), so satisfiability is monotone in ``T``.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    if time_limit_s is None:
        sat, assignment, stats = _solve(enc.clauses, solver_name)
    else:
        sat, assignment, stats = _solve_with_deadline(
            enc.clauses, solver_name, time_limit_s
        )
    t2 = time.perf_counter()
    plan: Plan | None = None
    if sat:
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


_Outcome = tuple[bool | None, list[int] | None, dict[str, Any]]


def _solve(clauses: Sequence[Sequence[int]], solver_name: str) -> _Outcome:
    with Solver(name=solver_name, bootstrap_with=clauses) as solver:
        sat = solver.solve()
        model = solver.get_model() if sat else None
        return sat, model, dict(solver.accum_stats() or {})


_WORKER = Path(__file__).with_name("_solver_worker.py")


def _solve_with_deadline(
    clauses: Sequence[Sequence[int]], solver_name: str, time_limit_s: float
) -> _Outcome:
    """Solve in a separate interpreter and kill it at the deadline.

    PySAT cannot interrupt CaDiCaL (``Solver.interrupt`` raises for it), so
    the limit is enforced at process level, which works for every solver. The
    child is a fresh ``python -P`` running ``_solver_worker.py``: unlike a
    forked child it is safe from a multi-threaded parent, and unlike a
    multiprocessing spawn it never re-imports the caller's ``__main__``.
    Returns ``(None, None, {})`` on timeout.
    """
    payload = pickle.dumps(([list(c) for c in clauses], solver_name))
    child = subprocess.Popen(
        [sys.executable, "-P", str(_WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = child.communicate(payload, timeout=time_limit_s)
    except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
        return None, None, {}
    if child.returncode != 0 or not out:
        raise RuntimeError(
            f"SAT solver child exited with status {child.returncode}: "
            f"{err.decode(errors='replace').strip()}"
        )
    sat, model, stats = pickle.loads(out)
    return sat, model, stats


def solve_optimal(
    instance: RoutingInstance,
    max_horizon: int = 30,
    options: EncodingOptions | None = None,
    solver_name: str = "cadical195",
    time_limit_s: float | None = None,
    budget_s: float | None = None,
    lower_bound_hint: int | None = None,
) -> SolveReport:
    """Minimum-shot plan by horizon deepening from the best lower bound.

    ``time_limit_s`` caps each SAT call; ``budget_s`` caps their sum.
    ``lower_bound_hint`` is a lower bound proven elsewhere (for example the
    bus-schedule bound); deepening starts at the larger of it and the
    distance bound, so horizons it already rules out are never re-refuted.
    """
    lb = instance.lower_bound()
    if lb is None:
        return SolveReport("unreachable", None, None, None, ())
    if lower_bound_hint is not None:
        lb = max(lb, lower_bound_hint)
    results: list[HorizonResult] = []
    spent = 0.0
    for horizon in range(lb, max_horizon + 1):
        limit = time_limit_s
        if budget_s is not None:
            remaining = budget_s - spent
            if remaining <= 0:
                return SolveReport("timeout", lb, None, None, tuple(results))
            limit = remaining if limit is None else min(limit, remaining)
        result, plan = solve_horizon(instance, horizon, options, solver_name, limit)
        spent += result.solve_s
        results.append(result)
        if result.sat is None:
            return SolveReport("timeout", lb, None, None, tuple(results))
        if result.sat:
            assert plan is not None
            return SolveReport("optimal", lb, len(plan.shots), plan, tuple(results))
    return SolveReport("horizon_exhausted", lb, None, None, tuple(results))
