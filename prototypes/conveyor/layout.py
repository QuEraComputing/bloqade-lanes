"""Home-layout heuristics for the conveyor grid (pure Python, stdlib only).

A layout maps each qubit to a home site, an even column of the grid. Under
palindrome moves the home layout is fixed for the whole circuit, so it is
chosen once from the full list of CZ layers.

Three heuristics, cheapest first:

- ``row_cluster``: breadth-first order of the interaction graph, cut into
  rows, then pair swaps between rows to keep interacting qubits in one row.
- ``estimate_anneal``: simulated annealing over swaps and relocations,
  scored by ``estimate_layer``, a closed-form step estimate.
- ``router_anneal``: the same annealing, scored by the router itself.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from itertools import pairwise

from conveyor import (
    Grid,
    RoutingError,
    Site,
    count_steps,
    directional_picks,
    disorder,
    targets_for,
)

Layer = Sequence[tuple[int, int]]
Home = dict[int, Site]


def home_sites(grid: Grid) -> list[Site]:
    return [(r, c) for r in range(grid.rows) for c in range(0, grid.cols, 2)]


def pair_weights(layers: Sequence[Layer]) -> Counter[frozenset[int]]:
    return Counter(frozenset(p) for layer in layers for p in layer)


# --- 1. row clustering ----------------------------------------------------------


def row_cluster(
    grid: Grid, qubits: Sequence[int], layers: Sequence[Layer], per_row: int | None
) -> Home:
    """Fill rows with graph-local qubit groups, then improve by row swaps.

    ``per_row`` caps qubits per row (default: as many as fit, which uses the
    fewest rows). Within a row, qubits keep their breadth-first order.
    """
    w = pair_weights(layers)
    nbrs: dict[int, Counter[int]] = defaultdict(Counter)
    for p, c in w.items():
        a, b = tuple(p)
        nbrs[a][b] += c
        nbrs[b][a] += c
    cap = per_row or grid.cols // 2
    rows_needed = math.ceil(len(qubits) / cap)
    if rows_needed > grid.rows:
        raise ValueError("too many qubits for the grid")

    # Breadth-first order from the lowest-degree qubit of each component.
    order: list[int] = []
    seen: set[int] = set()
    for start in sorted(qubits, key=lambda q: (sum(nbrs[q].values()), q)):
        if start in seen:
            continue
        queue = [start]
        seen.add(start)
        while queue:
            q = queue.pop(0)
            order.append(q)
            for n in sorted(nbrs[q], key=lambda n: (-nbrs[q][n], n)):
                if n not in seen:
                    seen.add(n)
                    queue.append(n)
    rows = [order[i * cap : (i + 1) * cap] for i in range(rows_needed)]

    def gain(q: int, src: list[int], dst: list[int]) -> int:
        return sum(nbrs[q][n] for n in dst) - sum(nbrs[q][n] for n in src if n != q)

    # Kernighan-Lin style: swap the best pair across two rows while it helps.
    improved = True
    while improved:
        improved = False
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                best = (0, None, None)
                for a in rows[i]:
                    for b in rows[j]:
                        g = gain(a, rows[i], rows[j]) + gain(b, rows[j], rows[i])
                        g -= 2 * nbrs[a][b]
                        if g > best[0]:
                            best = (g, a, b)
                if best[1] is not None:
                    a, b = best[1], best[2]
                    rows[i][rows[i].index(a)] = b
                    rows[j][rows[j].index(b)] = a
                    improved = True
    home: Home = {}
    for r, row in enumerate(rows):
        for k, q in enumerate(row):
            home[q] = (r, 2 * k)
    return home


# --- 1b. component stacking ---------------------------------------------------


def stack_components(
    grid: Grid, qubits: Sequence[int], layers: Sequence[Layer]
) -> Home:
    """Stack identical interaction components in different rows, same columns.

    Two components are identical when, with their qubits in breadth-first
    order, they have the same pairs in the same layers. Copies placed at the
    same columns in different rows give every row the same column shifts, so
    all rows can share one horizontal step (each crossing holds a mover). This
    is the transversal / repeated-block case. Components wider than a row are
    cut into full rows; qubits with no gates go last.
    """
    nbrs: dict[int, set[int]] = defaultdict(set)
    for layer in layers:
        for a, b in layer:
            nbrs[a].add(b)
            nbrs[b].add(a)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for q in sorted(qubits, key=lambda q: (len(nbrs[q]), q)):
        if q in seen:
            continue
        order, queue = [], [q]
        seen.add(q)
        while queue:
            x = queue.pop(0)
            order.append(x)
            for y in sorted(nbrs[x], key=lambda y: (len(nbrs[y]), y)):
                if y not in seen:
                    seen.add(y)
                    queue.append(y)
        comps.append(order)

    def signature(order: list[int]):
        idx = {q: i for i, q in enumerate(order)}
        return tuple(
            tuple(sorted(tuple(sorted((idx[a], idx[b]))) for a, b in layer if a in idx))
            for layer in layers
        )

    groups: dict[tuple, list[list[int]]] = defaultdict(list)
    for comp in comps:
        groups[(len(comp), signature(comp))].append(comp)
    width = grid.cols // 2  # home sites per row
    cursor = [0] * grid.rows
    home: Home = {}
    idle: list[int] = []

    def place(row: int, start: int, order: list[int]) -> None:
        for k, q in enumerate(order):
            home[q] = (row, 2 * (start + k))

    for (size, _), copies in sorted(groups.items(), key=lambda g: (-g[0][0], g[0])):
        if size == 1 and not nbrs[copies[0][0]]:
            idle += [c[0] for c in copies]
            continue
        if size > width:
            for order in copies:
                for i in range(0, size, width):
                    row = min(range(grid.rows), key=lambda r: (cursor[r], r))
                    if cursor[row] != 0:
                        raise ValueError("component too wide for the free rows")
                    chunk = order[i : i + width]
                    place(row, 0, chunk)
                    cursor[row] = width if len(chunk) == width else len(chunk)
            continue
        pending = list(copies)
        while pending:
            rows = sorted(range(grid.rows), key=lambda r: (cursor[r], r))
            rows = [r for r in rows if cursor[r] + size <= width]
            if not rows:
                raise ValueError("no room to stack components")
            start = cursor[rows[0]]
            rows = [r for r in rows if cursor[r] <= start][: len(pending)]
            for r in rows:
                place(r, start, pending.pop(0))
                cursor[r] = start + size
    free = [
        (r, 2 * c)
        for r in reversed(range(grid.rows))
        for c in reversed(range(width))
        if c >= cursor[r]
    ]
    for q in idle:
        home[q] = free.pop(0)
    return home


# --- 2. closed-form step estimate -----------------------------------------------


def _chains(pairs: list[tuple[int, int]]) -> int:
    """Fewest order-preserving groups: the longest non-increasing run."""
    # Sort by source; ties (same source tone) must share a destination, which
    # never happens for distinct atoms in one line, so treat them as conflicts.
    seq = [d for _, d in sorted(pairs, key=lambda p: (p[0], -p[1]))]
    # Longest non-increasing subsequence == patience piles over -d (strict).
    tails: list[int] = []
    for d in seq:
        x = -d
        i = bisect_left(tails, x + 1)  # non-decreasing in -d
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def _row_map_groups(moves: list[tuple[int, int]]) -> int:
    """Greedy colouring of row moves into monotone, injective row maps."""
    groups: list[list[tuple[int, int]]] = []
    for a, b in sorted(set(moves)):
        for g in groups:
            if all(
                (a < c and b < d) or (a > c and b > d) or (a == c and b == d)
                for c, d in g
            ):
                g.append((a, b))
                break
        else:
            groups.append([(a, b)])
    return len(groups)


def _merge_rows(
    legs: dict[int, list[tuple[int, int]]], statics: dict[int, set[int]]
) -> int:
    """Greedy count of horizontal steps when single-chain rows share steps.

    Rows ``r`` and ``r'`` can share a step when their legs form one
    consistent, order-preserving column map and neither row's moving columns
    hold a parked atom in the other row (every crossing is then a mover).
    """
    groups: list[tuple[dict[int, int], set[int], set[int]]] = []
    for r in sorted(legs, key=lambda r: -len(legs[r])):
        f = dict(legs[r])
        for gf, grows_static, gcols in groups:
            if any(gf.get(c, d) != d for c, d in f.items()):
                continue
            merged = {**gf, **f}
            order = sorted(merged.items())
            if any(a[1] >= b[1] for a, b in pairwise(order)):
                continue
            if set(f) & grows_static or gcols & statics[r]:
                continue
            gf.update(f)
            grows_static |= statics[r]
            gcols |= set(f)
            break
        else:
            groups.append((f, set(statics[r]), set(f)))
    return len(groups)


def estimate_movers(
    home: Home, layer: Layer, movers: Sequence[int], merge_rows: bool = False
) -> int:
    """Forward steps if each mover goes x-first: H chains + V groups.

    With ``merge_rows``, rows whose horizontal legs fit in one step are
    grouped into shared steps (see ``_merge_rows``).
    """
    h_by_row: dict[int, list[tuple[int, int]]] = defaultdict(list)
    v_moves: list[tuple[int, int]] = []
    moving = set(movers)
    for (a, b), m in zip(layer, movers):
        stay = b if m == a else a
        (rm, cm), (rs, cs) = home[m], home[stay]
        h_by_row[rm].append((cm, cs + 1))
        if rm != rs:
            v_moves.append((rm, rs))
    chains = {r: _chains(v) for r, v in h_by_row.items()}
    if merge_rows:
        statics: dict[int, set[int]] = defaultdict(set)
        for q, (r, c) in home.items():
            if q not in moving:
                statics[r].add(c)
        single = {r: v for r, v in h_by_row.items() if chains[r] == 1}
        h = sum(n for n in chains.values() if n > 1) + _merge_rows(single, statics)
    else:
        h = sum(chains.values())
    return h + (_row_map_groups(v_moves) if v_moves else 0)


def estimate_layer(home: Home, layer: Layer, merge_rows: bool = False) -> int:
    """Estimate with the mover of each pair chosen by coordinate descent.

    Ties are broken by ``disorder`` so the descent can cross plateaus.
    """

    def key(movers: list[int]) -> tuple[int, int]:
        return (
            estimate_movers(home, layer, movers, merge_rows),
            disorder(home, targets_for(home, layer, movers)),
        )

    starts = [[pick(a, b) for a, b in layer] for pick in directional_picks(home)]
    movers = min(starts, key=key)
    best = key(movers)
    improved = True
    while improved:
        improved = False
        for i, (a, b) in enumerate(layer):
            trial = list(movers)
            trial[i] = b if trial[i] == a else a
            if (e := key(trial)) < best:
                movers, best, improved = trial, e, True
    return best[0]


def router_layer(grid: Grid, home: Home, layer: Layer) -> int:
    """Router steps, best of "controls move" and "targets move"."""
    best = 10**6
    for movers in ([a for a, _ in layer], [b for _, b in layer]):
        try:
            n, _ = count_steps(grid, home, layer, movers)
        except RoutingError:
            continue
        best = min(best, n)
    return best


# --- 3. annealing -------------------------------------------------------------


def anneal(
    grid: Grid,
    layers: Sequence[Layer],
    init: Home,
    layer_cost: Callable[[Home, Layer], int],
    *,
    iters: int,
    seed: int = 0,
    t0: float = 1.0,
    t1: float = 0.02,
    relocate: float = 0.2,
    occupancy_matters: bool = False,
) -> tuple[Home, int]:
    """Simulated annealing over swaps and relocations to empty home sites.

    Only layers touching a changed qubit are rescored, unless
    ``occupancy_matters`` (the router sees parked atoms, so a relocation
    changes every layer).
    """
    rng = random.Random(seed)
    home = dict(init)
    qubits = sorted(home)
    sites = home_sites(grid)
    touching: dict[int, list[int]] = defaultdict(list)
    for i, layer in enumerate(layers):
        for p in layer:
            for q in p:
                touching[q].append(i)
    costs = [layer_cost(home, layer) for layer in layers]
    total = sum(costs)
    best_home, best_total = dict(home), total
    for it in range(iters):
        t = t0 * (t1 / t0) ** (it / max(1, iters - 1))
        occupied = set(home.values())
        free = [s for s in sites if s not in occupied]
        if free and rng.random() < relocate:
            u = rng.choice(qubits)
            old = home[u]
            home[u] = rng.choice(free)
            undo = [(u, old)]
            changed = range(len(layers)) if occupancy_matters else set(touching[u])
        else:
            u, v = rng.sample(qubits, 2)
            home[u], home[v] = home[v], home[u]
            undo = [(u, home[v]), (v, home[u])]
            changed = set(touching[u]) | set(touching[v])
        new = {i: layer_cost(home, layers[i]) for i in changed}
        delta = sum(new[i] - costs[i] for i in new)
        if delta <= 0 or rng.random() < math.exp(-delta / t):
            for i, c in new.items():
                costs[i] = c
            total += delta
            if total < best_total:
                best_home, best_total = dict(home), total
        else:
            for q, s in undo:
                home[q] = s
    return best_home, best_total
