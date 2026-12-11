"""Dump each benchmark kernel's CZ layers and home layout to JSON.

Runs the same front end as the physical benchmark suite (native -> place,
SequentialPlacePass, then the suite's layout heuristic on the physical Gemini
spec) and records, per case:

- ``home``: qubit -> [row, col] on the 32x5 physical grid,
- ``layers``: the CZ stages in program order, as lists of [control, target].

The router prototype only needs this file, so it stays pure Python.

Usage: uv run python prototypes/conveyor/extract_layers.py [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from benchmarks.kernels import BENCHMARK_CASES
from bloqade.analysis import address

from bloqade.lanes.analysis import layout
from bloqade.lanes.arch.gemini.physical import get_arch_spec
from bloqade.lanes.heuristics.physical.layout import (
    PhysicalLayoutHeuristicGraphPartitionCenterOut,
)
from bloqade.lanes.passes import SequentialPlacePass
from bloqade.lanes.transform import NativeToPlace

SPEC_JSON = (
    Path(__file__).resolve().parents[2]
    / "python/bloqade/lanes/arch/gemini/physical/_physical_spec.json"
)


def word_site_to_grid() -> dict[tuple[int, int], tuple[int, int]]:
    spec = json.loads(SPEC_JSON.read_text(encoding="utf-8"))
    table = {}
    for w, word in enumerate(spec["words"]):
        for s, (x, y) in enumerate(word["sites"]):
            table[(w, s)] = (y, x)  # (row, col)
    return table


def extract(case, arch_spec, grid_of):
    # The physical suite forces every case through the physical front end
    # (benchmarks.cli._apply_architecture_mode), so do the same here.
    heuristic = PhysicalLayoutHeuristicGraphPartitionCenterOut(arch_spec=arch_spec)
    place_mt = NativeToPlace(arch_spec=arch_spec).emit(case.kernel)
    SequentialPlacePass(place_mt.dialects)(place_mt)

    address_analysis = address.AddressAnalysis(place_mt.dialects)
    address_frame, _ = address_analysis.run_no_raise(place_mt)
    all_qubits = tuple(range(address_analysis.next_address))
    analysis = layout.LayoutAnalysis(
        place_mt.dialects, heuristic, address_frame.entries, all_qubits
    )
    initial_layout = analysis.get_layout_no_raise(place_mt)

    home = {}
    for q, loc in enumerate(initial_layout):
        assert loc.zone_id == 0
        home[q] = list(grid_of[(loc.word_id, loc.site_id)])
    layers = [[list(pair) for pair in stage] for stage in analysis.stages]
    return {"home": home, "layers": layers}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "prototypes/conveyor/layers.json")
    arch_spec = get_arch_spec()
    grid_of = word_site_to_grid()
    data = {}
    for case in BENCHMARK_CASES:
        data[case.case_id] = extract(case, arch_spec, grid_of)
        d = data[case.case_id]
        print(
            f"{case.case_id:22s} qubits={len(d['home']):3d} "
            f"layers={len(d['layers']):4d} "
            f"cz={sum(len(layer) for layer in d['layers']):5d}"
        )
    out.write_text(json.dumps(data), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
