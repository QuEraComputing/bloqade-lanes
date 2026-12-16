"""Child process for time-limited SAT calls.

Run as a script by ``solve._solve_with_deadline``: it reads a pickled
``(clauses, solver_name)`` from stdin, solves, and writes a pickled
``(sat, model, stats)`` to stdout. It imports nothing but PySAT, and the
parent starts it with ``python -P``, so the caller's ``__main__`` is never
re-imported and this file's directory is not put on the import path.
"""

from __future__ import annotations

import pickle
import sys
from collections.abc import Sequence
from typing import Any


def solve(
    clauses: Sequence[Sequence[int]], solver_name: str
) -> tuple[bool | None, list[int] | None, dict[str, Any]]:
    from pysat.solvers import Solver

    with Solver(name=solver_name, bootstrap_with=clauses) as solver:
        sat = solver.solve()
        model = solver.get_model() if sat else None
        stats = dict(solver.accum_stats() or {})
    return sat, model, stats


def main() -> None:
    clauses, solver_name = pickle.load(sys.stdin.buffer)
    pickle.dump(solve(clauses, solver_name), sys.stdout.buffer)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
