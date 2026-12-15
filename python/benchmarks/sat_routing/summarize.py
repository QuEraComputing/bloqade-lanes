"""Turn the CSVs from ``experiments.py`` into the markdown tables of the note.

python -m benchmarks.sat_routing.summarize --out /tmp/sat
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path


def _load(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(value: str) -> float | None:
    return float(value) if value not in ("", "None") else None


def _med(values: Iterable[float | None]) -> float | None:
    xs = [v for v in values if v is not None]
    return statistics.median(xs) if xs else None


def _fmt(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "–"
    if x == 0:
        return "0"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{digits}g}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _group(
    rows: list[dict[str, str]], key: Callable[[dict[str, str]], tuple[object, ...]]
) -> dict[tuple[object, ...], list[dict[str, str]]]:
    out: dict[tuple[object, ...], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return dict(sorted(out.items(), key=lambda kv: tuple(map(str, kv[0]))))


def _solved(rs: list[dict[str, str]]) -> str:
    return f"{sum(r['status'] == 'optimal' for r in rs)}/{len(rs)}"


def density(out: Path) -> str:
    rows = _load(out / "density_instances.csv")
    body = []
    groups = _group(rows, lambda r: (r["arch"], int(r["atoms"])))
    for (arch, atoms), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):  # type: ignore[arg-type]
        body.append(
            [
                str(arch),
                str(atoms),
                _solved(rs),
                _fmt(_med(_f(r["optimum"]) for r in rs)),
                _fmt(_med(_f(r["gap"]) for r in rs)),
                _fmt(_med(_f(r["final_clauses"]) for r in rs)),
                _fmt(_med(_f(r["proof_unsat_s"]) for r in rs)),
                _fmt(_med(_f(r["final_sat_s"]) for r in rs)),
                _fmt(_med(_f(r["total_solve_s"]) for r in rs)),
                _fmt(max((_f(r["total_solve_s"]) or 0.0) for r in rs)),
            ]
        )
    return _table(
        [
            "arch",
            "atoms",
            "solved",
            "T*",
            "T*−LB",
            "clauses at T*",
            "refute T*−1 (s)",
            "solve T* (s)",
            "total (s)",
            "max total (s)",
        ],
        body,
    )


def constraints(out: Path) -> str:
    rows = _load(out / "constraints_instances.csv")
    body = []
    for (cap, blocked), rs in _group(
        rows, lambda r: (r["capacity"], int(r["blocked"]))
    ).items():
        body.append(
            [
                str(cap),
                str(blocked),
                _solved(rs),
                _fmt(_med(_f(r["lower_bound"]) for r in rs)),
                _fmt(_med(_f(r["optimum"]) for r in rs)),
                _fmt(_med(_f(r["calls"]) for r in rs)),
                _fmt(_med(_f(r["final_clauses"]) for r in rs)),
                _fmt(_med(_f(r["total_solve_s"]) for r in rs)),
                _fmt(max((_f(r["total_solve_s"]) or 0.0) for r in rs)),
            ]
        )
    return _table(
        [
            "capacity",
            "blocked",
            "solved",
            "LB",
            "T*",
            "SAT calls",
            "clauses at T*",
            "total (s)",
            "max (s)",
        ],
        body,
    )


def ablation(out: Path) -> str:
    """Encoding variants compare conflicts (deterministic); solvers compare time."""
    rows = _load(out / "ablation_instances.csv")
    base = {
        (r["arch"], r["seed"]): _f(r["total_conflicts"])
        for r in rows
        if r["variant"] == "default" and r["status"] == "optimal"
    }
    body = []
    for (arch, variant), rs in _group(
        rows, lambda r: (r["arch"], r["variant"])
    ).items():
        ratios = []
        for r in rs:
            b = base.get((r["arch"], r["seed"]))
            v = _f(r["total_conflicts"])
            if b and v and r["status"] == "optimal" and r["solver"] == "cadical195":
                ratios.append(math.log(v / b))
        geo = math.exp(statistics.mean(ratios)) if ratios else None
        body.append(
            [
                str(arch),
                str(variant),
                _solved(rs),
                _fmt(_med(_f(r["final_variables"]) for r in rs)),
                _fmt(_med(_f(r["final_clauses"]) for r in rs)),
                _fmt(_med(_f(r["total_conflicts"]) for r in rs)),
                _fmt(geo),
                _fmt(_med(_f(r["total_solve_s"]) for r in rs)),
            ]
        )
    return _table(
        [
            "arch",
            "variant",
            "solved",
            "vars at T*",
            "clauses at T*",
            "conflicts",
            "conflicts × default (geo mean)",
            "total (s)",
        ],
        body,
    )


def archs(out: Path) -> str:
    rows = _load(out / "archs_instances.csv")
    body = []
    order = list(dict.fromkeys(r["arch"] for r in rows))
    groups = _group(rows, lambda r: (r["arch"],))
    for arch in order:
        rs = groups[(arch,)]
        r0 = rs[0]
        cells = [
            arch,
            r0["locations"],
            r0["lanes"],
            r0["groups"],
            r0["atoms"],
            _solved(rs),
            _fmt(_med(_f(r["optimum"]) for r in rs)),
            _fmt(_med(_f(r["final_clauses"]) for r in rs)),
            _fmt(_med(_f(r["total_solve_s"]) for r in rs)),
        ]
        for h in ("entropy", "astar", "ids"):
            excess = []
            for r in rs:
                opt, got = _f(r["optimum"]), _f(r.get(f"{h}_shots", ""))
                if opt is not None and got is not None:
                    excess.append(got - opt)
            cells.append(
                f"{sum(e == 0 for e in excess)}/{len(excess)} (+{_fmt(statistics.mean(excess), 2)})"
                if excess
                else "–"
            )
        body.append(cells)
    return _table(
        [
            "arch",
            "\\|V\\|",
            "\\|Λ\\|",
            "K",
            "atoms",
            "solved",
            "T*",
            "clauses at T*",
            "total (s)",
            "entropy = T* (mean excess)",
            "A* = T*",
            "IDS = T*",
        ],
        body,
    )


def explicit(out: Path) -> str:
    rows = _load(out / "explicit_instances.csv")
    body = []
    groups = _group(rows, lambda r: (r["arch"], int(r["atoms"])))
    for (arch, atoms), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):  # type: ignore[arg-type]
        body.append(
            [
                str(arch),
                str(atoms),
                ", ".join(r["optimum"] for r in rs),
                ", ".join(
                    r["bfs_states"] + ("" if r["bfs_complete"] == "True" else "+")
                    for r in rs
                ),
                _fmt(statistics.mean(float(r["bfs_branching"]) for r in rs), 3),
                _fmt(_med(_f(r["bfs_s"]) for r in rs)),
                _fmt(_med(_f(r["total_solve_s"]) for r in rs)),
            ]
        )
    return _table(
        [
            "arch",
            "atoms",
            "T*",
            "BFS states (+ = capped)",
            "branching",
            "BFS (s)",
            "SAT (s)",
        ],
        body,
    )


SECTIONS: dict[str, Callable[[Path], str]] = {
    "density": density,
    "constraints": constraints,
    "ablation": ablation,
    "archs": archs,
    "explicit": explicit,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("sat_results"))
    args = parser.parse_args(argv)
    for name, fn in SECTIONS.items():
        if (args.out / f"{name}_instances.csv").exists():
            print(f"### {name}\n\n{fn(args.out)}\n")


if __name__ == "__main__":
    main()
