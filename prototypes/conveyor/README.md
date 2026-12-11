# Conveyor-bus router prototype

A pure-Python router for a grid in which any horizontal or vertical shift can
run in one AOD step, used to estimate what such an architecture would buy over
the current physical Gemini spec on the routing benchmark kernels.

## Model

- **Grid**: the physical Gemini geometry, 5 rows x 32 columns. CZ pairs are
  columns `(2k, 2k+1)`; home sites are the even columns, so the odd column of
  every pair is free at home.
- **Step**: one AOD operation along one axis. The AOD selects rows x columns
  and moves each tone by its own amount (the shift is not rigid), but tones
  cannot cross or merge. Every atom at a selected crossing rides along, so a
  step may not pick up an atom that isn't meant to move, and it may not drop
  onto one either.
- **Cost**: every step takes the same time: the longest move on the grid,
  889 us (full width, with a half-pitch step off the row and back, under the
  repo's constant-jerk `MotionModel`). A second column prices vertical steps at
  the longest vertical move instead (451 us).
- **Palindrome**: each CZ layer goes home -> CZ configuration -> home by
  replaying its forward steps in reverse, so a layer costs twice its forward
  step count. The drop-off rule above is what makes every reversed step legal.

`check_layer` replays every layer forward and reversed against these rules
independently of the router, and checks that each gate pair is adjacent on a CZ
pair, no other atoms are, and the atoms end at home. Every number below passed it.

## Router

Per CZ layer, one atom of each pair moves to the free odd column beside its
partner.

1. **Plan**: hill-climb over (which atom moves, which route) per pair. Routes
   are the two L-shapes (x-then-y, y-then-x), a detour through the odd column
   beside the source, and a detour through any empty row. Each plan is scored
   by running the router.
2. **Batch**: build each step greedily as the largest legal set of ready legs,
   closing over riders and vacating atoms. With `--pilot k`, up to `k`
   candidate steps per axis are scored by greedy rollouts.
3. **Deadlocks**: reroute a blocked mover through free waypoints, or park it
   on a free site in its row or column.

## Results

Same kernels, the same CZ layers and the same home layout as the
`pipeline_default` row of `python/benchmarks/harness/latest_physical.csv`.
Gemini time prices each move event at its longest lane.

`python3 run.py --policy joint --pilot 4`:

| case | CZ layers | Gemini events | conveyor steps | ratio | lower bound | Gemini ms | conveyor ms (all steps 889 us) | ratio | ms, V at 451 us | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| adder_4 | 7 | 16 | 16 | 1.00 | 14 | 8.1 | 14.2 | 1.75 | 14.2 | 1.75 |
| adder_64 | 257 | 1472 | 1290 | 0.88 | 958 | 832 | 1147 | 1.38 | 880 | 1.06 |
| bv_70 | 36 | 176 | 128 | 0.73 | 128 | 102 | 114 | 1.11 | 89 | 0.87 |
| ghz_4 | 2 | 4 | 4 | 1.00 | 4 | 1.9 | 3.6 | 1.84 | 3.6 | 1.84 |
| ghz_6 | 3 | 6 | 6 | 1.00 | 6 | 2.9 | 5.3 | 1.83 | 5.3 | 1.83 |
| qpe_9 | 42 | 134 | 84 | 0.63 | 84 | 66 | 75 | 1.13 | 75 | 1.13 |
| steane_logical_5 | 3 | 12 | 8 | 0.67 | 6 | 6.2 | 7.1 | 1.15 | 7.1 | 1.15 |
| steane_physical_35 | 3 | 96 | 40 | 0.42 | 12 | 54 | 36 | 0.66 | 29 | 0.54 |
| trotter_rand_35 | 56 | 940 | 484 | 0.51 | 212 | 512 | 430 | 0.84 | 354 | 0.69 |
| **total** | | **2856** | **2060** | **0.72** | 1424 | **1586** | **1831** | **1.15** | **1458** | **0.92** |

The lower bound is two steps per layer, plus two when any pair spans two rows.
It is loose; see below.

Total conveyor steps by policy:

| policy | steps |
|---|---|
| `control` (control always moves, L-routes) | 2398 |
| `target` | 2482 |
| `local` (choose the mover per pair) | 2096 |
| `joint` (mover + route per pair) | 2076 |
| `joint --pilot 4` | 2060 |
| `joint --pilot 4 --parity-split` (one tone parity per step) | 2140 |

The best palindrome Gemini strategy per case (not one strategy) totals 2656
events.

## Findings

- **Fewer steps everywhere, but faster only on parallel circuits.** Steps fall
  28% overall and 49-58% on the two wide circuits. Gemini's move events
  average about 550 us, and pricing every step at the longest move (889 us)
  costs about 1.6x per step. So the conveyor is faster only when it more than
  halves the step count. That happens for `steane_physical_35` and
  `trotter_rand_35`, not for the serial kernels (1-2 gates per layer), where
  Gemini already needs only 2-4 short events per layer.
- **Horizontal steps are almost always single-row.** In `trotter_rand_35`, 148
  of 155 horizontal steps touch one row. Dense home rows put atoms at the
  crossings a multi-row step would pick up. Crossing moves within one row split
  that row's horizontal leg further. Vertical legs run in the mostly empty odd
  columns and batch well.
- **Placement matters more than routing.** Smarter mover choice cut 12% (2398 ->
  2096). Rollouts and route templates added about 2%.
- **A checkerboard home layout with naive re-seating made things worse**
  (`trotter_rand_35` 546, `steane_physical_35` 48). It frees the crossings but
  scatters interacting qubits, which costs more than it saves. A home layout
  built for this cost model is the open lever.
- **The one-parity-per-step constraint is cheap**: +4% steps.

## Files

- `conveyor.py`: model, step legality, router, planners and checker (stdlib only).
- `run.py`: routes every case and prints the tables above.
- `layers.json`: CZ layers and home layout per case, from `extract_layers.py`.
- `baseline_time.json`: Gemini events and time, plus conveyor step times, from
  `baseline_time.py`.
- `extract_layers.py`, `baseline_time.py`: need the repo environment
  (`uv run python prototypes/conveyor/<script>.py`); everything else is plain
  `python3`.
- `test_conveyor.py`: `uv run python -m pytest prototypes/conveyor --rootdir prototypes/conveyor`.
