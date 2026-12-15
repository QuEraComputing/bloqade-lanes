"""Child-process entry point for time-limited SAT calls.

Kept separate and import-light (PySAT only), because the forkserver or spawn
child imports this module before it can run the solve.
"""

from __future__ import annotations

from collections.abc import Sequence
from multiprocessing.connection import Connection


def solve_in_child(
    conn: Connection, clauses: Sequence[Sequence[int]], solver_name: str
) -> None:
    from pysat.solvers import Solver

    with Solver(name=solver_name, bootstrap_with=clauses) as solver:
        sat = solver.solve()
        model = solver.get_model() if sat else None
        stats = dict(solver.accum_stats() or {})
    conn.send((sat, model, stats))
    conn.close()
