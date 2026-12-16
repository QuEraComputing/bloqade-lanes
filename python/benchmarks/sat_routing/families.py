"""Two growing architecture families for complexity studies.

Both lay an ``R × C`` grid in one zone. Word ``c`` is column ``c`` and its site
``r`` is row ``r``. Columns ``(2c, 2c+1)`` are entangling word pairs, so a CZ
slot is two horizontally adjacent sites in one row (Gemini's even/odd columns).

* :func:`hypercube_grid` (family H): one site bus per bit of the row index and
  one word bus per bit of the column index, each flipping that bit (0 -> 1
  forward). Rows and columns are hypercubes; ``R`` and ``C`` are powers of two.
* :func:`shift_grid` (family S): one site bus per vertical shift ``d`` (rows
  ``0..R-1-d`` -> ``d..R-1``) and one word bus per horizontal shift, so any row
  reaches any row and any column any column in one hop. Source and
  destination ranges overlap: these are conveyor buses.

Every bus runs in lockstep over the whole grid, as on Gemini, and backward as
well as forward.
"""

from __future__ import annotations

import json


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and n & (n - 1) == 0


def _spec(
    rows: int,
    cols: int,
    site_buses: list[dict[str, list[int]]],
    word_buses: list[dict[str, list[int]]],
) -> str:
    spec = {
        "version": "2.0",
        "words": [{"sites": [[c, r] for r in range(rows)]} for c in range(cols)],
        "zones": [
            {
                "name": "grid",
                "grid": {
                    "x_start": 0.0,
                    "y_start": 0.0,
                    "x_spacing": [2.0 if c % 2 == 0 else 8.0 for c in range(cols - 1)],
                    "y_spacing": [10.0] * (rows - 1),
                },
                "site_buses": site_buses,
                "word_buses": word_buses,
                "words_with_site_buses": list(range(cols)) if site_buses else [],
                "sites_with_word_buses": list(range(rows)) if word_buses else [],
                "entangling_pairs": [[c, c + 1] for c in range(0, cols - 1, 2)],
            }
        ],
        "zone_buses": [],
        "modes": [{"name": "all", "zones": [0], "bitstring_order": []}],
    }
    return json.dumps(spec)


def _bit_buses(n: int) -> list[dict[str, list[int]]]:
    buses = []
    for b in range(n.bit_length() - 1):
        src = [i for i in range(n) if not (i >> b) & 1]
        buses.append({"src": src, "dst": [i | (1 << b) for i in src]})
    return buses


def _shift_buses(n: int) -> list[dict[str, list[int]]]:
    return [{"src": list(range(n - d)), "dst": list(range(d, n))} for d in range(1, n)]


def hypercube_grid(rows: int, cols: int) -> str:
    """Family H: hypercube along rows and along columns."""
    if not (_is_power_of_two(rows) and _is_power_of_two(cols)):
        raise ValueError("hypercube_grid needs power-of-two rows and columns")
    return _spec(rows, cols, _bit_buses(rows), _bit_buses(cols))


def shift_grid(rows: int, cols: int) -> str:
    """Family S: every horizontal and every vertical shift."""
    if rows < 1 or cols < 2:
        raise ValueError("shift_grid needs at least one row and two columns")
    return _spec(rows, cols, _shift_buses(rows), _shift_buses(cols))


def parse_family(name: str) -> tuple[str, int, int] | None:
    """``"H8x16"`` -> ``("H", 8, 16)``; ``None`` for a name that is not a family."""
    if len(name) < 4 or name[0] not in "HS" or "x" not in name:
        return None
    rows, _, cols = name[1:].partition("x")
    if not (rows.isdigit() and cols.isdigit()):
        return None
    return name[0], int(rows), int(cols)


def family_json(name: str) -> str:
    kind, rows, cols = parse_family(name) or ("", 0, 0)
    if kind == "H":
        return hypercube_grid(rows, cols)
    if kind == "S":
        return shift_grid(rows, cols)
    raise ValueError(f"not a family name: {name!r}")


def hypercube_bus_bound(
    target: dict[int, int], initial: dict[int, int], rows: int, cols: int
) -> int:
    """Exact bus-schedule relaxation on family H: the number of distinct
    (axis, bit, direction) flips the atoms need.

    An atom needs one flip, in a fixed direction, for each bit where its row
    or column differs from its target; only that bit's bus supplies it, and
    flips commute, so any schedule containing every needed flip serves every
    atom. Location ``v`` is column ``v // rows``, row ``v % rows``.
    """
    need: set[tuple[str, int, int]] = set()
    for q, goal in target.items():
        start = initial[q]
        r0, c0, r1, c1 = start % rows, start // rows, goal % rows, goal // rows
        for b in range(rows.bit_length() - 1):
            if (r0 >> b) & 1 != (r1 >> b) & 1:
                need.add(("row", b, (r1 >> b) & 1))
        for b in range(cols.bit_length() - 1):
            if (c0 >> b) & 1 != (c1 >> b) & 1:
                need.add(("col", b, (c1 >> b) & 1))
    return len(need)


def hypercube_required_groups(
    model: object, target: dict[int, int], initial: dict[int, int], rows: int, cols: int
) -> frozenset[int]:
    """Indices of the bus groups that every plan on family H must use.

    Row bit ``b`` is site bus ``b`` and column bit ``b`` word bus ``b``;
    a 0 -> 1 flip runs the bus forward, 1 -> 0 backward.
    """
    from .model import RoutingModel

    assert isinstance(model, RoutingModel)
    wanted: set[tuple[int, int, int]] = set()
    for q, goal in target.items():
        start = initial[q]
        r0, c0, r1, c1 = start % rows, start // rows, goal % rows, goal // rows
        for b in range(rows.bit_length() - 1):
            if (r0 >> b) & 1 != (r1 >> b) & 1:
                wanted.add((0, b, 0 if (r1 >> b) & 1 else 1))
        for b in range(cols.bit_length() - 1):
            if (c0 >> b) & 1 != (c1 >> b) & 1:
                wanted.add((1, b, 0 if (c1 >> b) & 1 else 1))
    return frozenset(
        g.index for g in model.groups if (g.key[0], g.key[2], g.key[3]) in wanted
    )
