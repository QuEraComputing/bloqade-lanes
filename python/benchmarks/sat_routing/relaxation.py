"""Bus-schedule relaxation: a lower bound on the shot count from bus ordering alone.

Keep only the rule that each shot runs one bus group; drop rectangles,
occupancy and forced movement. Then a plan is a sequence of bus groups
``g_1..g_T``, and it suffices that every atom can reach its target by a walk
that takes at most one lane per shot, lane ``s`` (if any) in group ``g_s``.
Every real plan is such a sequence, so the relaxed optimum ``T_bus`` is a valid
lower bound on ``T*``. It is a shortest common supersequence over the atoms'
route languages: what remains of routing once congestion is ignored.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from pysat.card import CardEnc, EncType
from pysat.formula import IDPool

from .model import RoutingInstance


@dataclass(frozen=True)
class BusBound:
    status: str
    """``proved`` (``value`` is the relaxed optimum) or ``timeout``."""
    value: int
    """The relaxed optimum when proved; otherwise the best proven lower bound."""
    schedule: tuple[int, ...]
    solve_s: float


def _relaxed_clauses(
    instance: RoutingInstance, horizon: int
) -> tuple[list[list[int]], dict[tuple[int, int], int]] | None:
    model, T = instance.model, horizon
    pool = IDPool()
    clauses: list[list[int]] = []
    G = {
        (k, s): pool.id(("G", k, s)) for k in range(len(model.groups)) for s in range(T)
    }
    for s in range(T):
        lits = [G[k, s] for k in range(len(model.groups))]
        clauses += CardEnc.atmost(
            lits, 1, vpool=pool, encoding=EncType.seqcounter
        ).clauses
    for q in instance.qubits:
        goal = instance.target.get(q)
        if goal is None:
            continue
        d0 = model.distances(instance.initial[q], instance.blocked)
        dT = model.distances(goal, instance.blocked, reverse=True)
        allowed = [
            {
                v
                for v in range(len(model.locations))
                if d0[v] is not None
                and dT[v] is not None
                and d0[v] <= t  # type: ignore[operator]
                and dT[v] <= T - t  # type: ignore[operator]
            }
            for t in range(T + 1)
        ]
        if goal not in allowed[T]:
            return None
        R = {(v, t): pool.id(("R", q, v, t)) for t in range(T + 1) for v in allowed[t]}
        clauses.append([R[instance.initial[q], 0]])
        clauses.append([R[goal, T]])
        for t in range(1, T + 1):
            for v in allowed[t]:
                support = [R[v, t - 1]] if v in allowed[t - 1] else []
                for li in model.in_lanes[v]:
                    lane = model.lanes[li]
                    if lane.src not in allowed[t - 1]:
                        continue
                    m = pool.id(("M", q, li, t - 1))
                    clauses += [[-m, R[lane.src, t - 1]], [-m, G[lane.group, t - 1]]]
                    support.append(m)
                clauses.append([-R[v, t], *support])
    return clauses, G


def bus_schedule_bound(
    instance: RoutingInstance,
    max_horizon: int = 60,
    time_limit_s: float = 60.0,
) -> BusBound:
    """Smallest ``T`` for which the relaxation is satisfiable, from the distance bound up."""
    lb = instance.lower_bound()
    assert lb is not None, "a target is unreachable"
    start = time.perf_counter()
    for horizon in range(lb, max_horizon + 1):
        remaining = time_limit_s - (time.perf_counter() - start)
        if remaining <= 0:
            return BusBound("timeout", horizon, (), time.perf_counter() - start)
        built = _relaxed_clauses(instance, horizon)
        if built is None:
            continue
        clauses, G = built
        from .solve import _solve_with_deadline

        sat, assignment, _ = _solve_with_deadline(clauses, "cadical195", remaining)
        if sat is None:
            return BusBound("timeout", horizon, (), time.perf_counter() - start)
        if sat:
            assert assignment is not None
            true = {lit for lit in assignment if lit > 0}
            schedule = tuple(
                k
                for s in range(horizon)
                for k in range(len(instance.model.groups))
                if G[k, s] in true
            )
            return BusBound("proved", horizon, schedule, time.perf_counter() - start)
    return BusBound("timeout", max_horizon + 1, (), time.perf_counter() - start)
