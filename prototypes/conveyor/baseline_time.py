"""Gemini baseline: move events and transport time per benchmark case.

Compiles each case with the shipped PhysicalPipeline default (the
``pipeline_default`` benchmark row, palindrome) and with the two no-return
strategies (``rust_loose_goal``, ``rust_receding_horizon``), and prices every
move event at its longest lane, the AOD op's duration under the repo's
constant-jerk motion model. Also prices the conveyor prototype's uniform step:
the longest horizontal and vertical moves on the 32x5 grid, stepping off the
row/column like the Gemini lane paths do.

Usage: uv run python prototypes/conveyor/baseline_time.py [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from benchmarks.kernels import BENCHMARK_CASES

from bloqade.lanes.arch.gemini.physical import get_arch_spec
from bloqade.lanes.arch.metrics import MoveMetricCalculator
from bloqade.lanes.bytecode import MotionModel
from bloqade.lanes.dialects import move, place
from bloqade.lanes.heuristics.physical import (
    NoReturnPlacementStrategy,
    RecedingHorizonNoReturnPlacementStrategy,
)
from bloqade.lanes.heuristics.physical.layout import (
    PhysicalLayoutHeuristicGraphPartitionCenterOut,
)
from bloqade.lanes.heuristics.physical.movement import (
    make_physical_placement_strategy,
)
from bloqade.lanes.transform import PhysicalPipeline


def main() -> None:
    out = Path(
        sys.argv[1] if len(sys.argv) > 1 else "prototypes/conveyor/baseline_time.json"
    )
    spec = get_arch_spec()
    metric = MoveMetricCalculator(spec)
    mm = MotionModel()
    result: dict = {
        "conveyor_step_us": {
            # Longest moves on the grid: x 0..152 um, y 0..40 um, with a
            # half-pitch step off the line and back (3 segments).
            "H": mm.lane_duration_us([(0, 0), (0, 5), (152, 5), (152, 0)]),
            "V": mm.lane_duration_us([(0, 0), (1, 0), (1, 40), (0, 40)]),
        },
        "gemini_lane_us_max": max(
            metric.get_lane_duration_us(lane) for lane in spec.iter_all_lanes()
        ),
        "cases": {},
    }
    strategies = {
        "pipeline_default": lambda: make_physical_placement_strategy(arch_spec=spec),
        "rust_loose_goal": lambda: NoReturnPlacementStrategy(arch_spec=spec),
        "rust_receding_horizon": lambda: RecedingHorizonNoReturnPlacementStrategy(
            arch_spec=spec
        ),
    }
    result["strategies"] = {}
    for sid, build in strategies.items():
        per_case = result["strategies"][sid] = {}
        for case in BENCHMARK_CASES:
            move_mt = PhysicalPipeline(
                arch_spec=spec,
                layout_heuristic=PhysicalLayoutHeuristicGraphPartitionCenterOut(
                    arch_spec=spec
                ),
                placement_strategy=build(),
            ).emit(case.kernel)
            # As the benchmark harness does: a failed placement leaves CZs
            # unlowered rather than raising.
            if any(
                isinstance(stmt, place.CZ) for stmt in move_mt.callable_region.walk()
            ):
                print(f"{sid:22s} {case.case_id:22s} failed: CZ left unlowered")
                continue
            events = 0
            time_us = 0.0
            for stmt in move_mt.callable_region.walk():
                if isinstance(stmt, move.Move):
                    events += 1
                    time_us += max(
                        metric.get_lane_duration_us(lane) for lane in stmt.lanes
                    )
            per_case[case.case_id] = {"events": events, "time_us": time_us}
            print(
                f"{sid:22s} {case.case_id:22s} events={events:5d} "
                f"time={time_us / 1e3:9.1f} ms",
                flush=True,
            )
    # Back-compat: the palindrome default under "cases".
    result["cases"] = result["strategies"]["pipeline_default"]
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result["conveyor_step_us"], indent=1))


if __name__ == "__main__":
    main()
