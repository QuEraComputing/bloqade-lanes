"""Does optimising one CZ layer at a time hurt the next? Greedy vs lookahead.

Run: ``python -m benchmarks.sat_routing.lookahead_bench out.csv``.

Each instance is two consecutive CZ layers on atoms that start on home sites.
Totals are shots over both layers:

* ``sat_greedy``: layer 1 optimal, then layer 2 optimal from wherever the
  solver happened to end layer 1;
* ``sat_lex``: layer 1 kept optimal, layer 2 as cheap as possible given that;
* ``sat_joint``: the fewest shots over both layers (layer 1 may be longer);
* ``nohome``: NoHome placement layer by layer;
* ``receding``: RecedingHorizonCzPlacement with the next layer as lookahead.
"""

from __future__ import annotations

import csv
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from .encoding import EncodingOptions
from .experiments import ARCHS
from .model import RoutingInstance, RoutingModel
from .replay import PlanError, replay
from .solve import solve_optimal

LIMIT_S, BUDGET_S = 60.0, 180.0


def make_layers(
    model: RoutingModel, atoms: int, pairs_per_layer: int, seed: int
) -> tuple[dict[int, int], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    rng = random.Random(seed)
    home = [
        v for v, loc in enumerate(model.locations) if model.arch.is_home_position(loc)
    ]
    initial = dict(enumerate(rng.sample(home, atoms)))
    order = list(range(atoms))
    rng.shuffle(order)
    first = tuple((order[2 * i], order[2 * i + 1]) for i in range(pairs_per_layer))
    rng.shuffle(order)
    second = tuple((order[2 * i], order[2 * i + 1]) for i in range(pairs_per_layer))
    return initial, first, second


def _sat_rows(model: RoutingModel, initial, first, second) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    out: dict[str, Any] = {}
    t0 = time.perf_counter()
    one = solve_optimal(
        RoutingInstance(model, initial, {}, pairs=first),
        time_limit_s=LIMIT_S,
        budget_s=BUDGET_S,
    )
    if one.plan is None or one.optimum is None:
        return out
    end = one.plan.states[-1]
    two = solve_optimal(
        RoutingInstance(model, end, {}, pairs=second),
        time_limit_s=LIMIT_S,
        budget_s=BUDGET_S,
    )
    out["layer1_opt"] = one.optimum
    if two.optimum is not None:
        out["sat_greedy"] = one.optimum + two.optimum
    joint_inst = RoutingInstance(model, initial, {}, pairs=first, next_pairs=second)
    lex = solve_optimal(
        joint_inst,
        options=EncodingOptions(first_cz_by=one.optimum),
        time_limit_s=LIMIT_S,
        budget_s=BUDGET_S,
    )
    if lex.plan is not None:
        replay(joint_inst, lex.plan.lane_addresses(model.lanes), lex.plan.milestones)
        out["sat_lex"] = lex.optimum
    joint = solve_optimal(joint_inst, time_limit_s=LIMIT_S, budget_s=BUDGET_S)
    if joint.plan is not None:
        replay(
            joint_inst, joint.plan.lane_addresses(model.lanes), joint.plan.milestones
        )
        out["sat_joint"] = joint.optimum
        out["joint_layer1"] = joint.plan.milestones[0]
    out["sat_s"] = round(time.perf_counter() - t0, 2)
    return out


def _heuristic_total(model: RoutingModel, initial, first, second, kind: str) -> Any:  # type: ignore[no-untyped-def]
    from bloqade.lanes.bytecode._native import (
        MoveSearch,
        NoHomeCzPlacement,
        RecedingHorizonCzPlacement,
        SearchEngine,
        SolveStatus,
    )

    engine = SearchEngine.from_arch_spec(model.arch)
    placement: Any = (
        NoHomeCzPlacement(engine, MoveSearch.entropy())
        if kind == "nohome"
        else RecedingHorizonCzPlacement(engine, MoveSearch.entropy())
    )
    state = dict(initial)
    total = 0
    for layer, future in ((first, [list(second)]), (second, None)):
        start = {q: model.locations[v] for q, v in state.items()}
        result = placement.place(
            start,
            list(layer),
            [],
            max_expansions=20_000,
            future_layers=future if kind == "receding" else None,
        ).result
        if result.status != SolveStatus.SOLVED:
            return ""
        inst = RoutingInstance(model, state, {}, pairs=layer)
        try:
            states = replay(inst, result.move_layers)
        except PlanError:
            return "invalid"
        state = states[-1]
        total += len(result.move_layers)
    return total


def run(args: tuple[str, int, int, int]) -> dict[str, Any]:
    arch, atoms, pairs_per_layer, seed = args
    model = RoutingModel.from_json(ARCHS[arch].read_text())
    initial, first, second = make_layers(model, atoms, pairs_per_layer, seed)
    row: dict[str, Any] = {
        "arch": arch,
        "atoms": atoms,
        "pairs_per_layer": pairs_per_layer,
        "seed": seed,
    }
    row.update(_sat_rows(model, initial, first, second))
    row["nohome"] = _heuristic_total(model, initial, first, second, "nohome")
    row["receding"] = _heuristic_total(model, initial, first, second, "receding")
    return row


def main() -> None:
    jobs = [
        (arch, atoms, pairs, seed)
        for arch, atoms, pairs in (
            ("2x2_s4", 6, 2),
            ("2x2_s4", 6, 3),
            ("4x2_s4", 6, 2),
            ("4x2_s4", 8, 3),
            ("gemini_physical", 6, 2),
            ("gemini_physical", 8, 3),
        )
        for seed in range(5)
    ]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(run, jobs):
            rows.append(row)
            print(row, flush=True)
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    out = sys.argv[1] if len(sys.argv) > 1 else "lookahead_bench.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
