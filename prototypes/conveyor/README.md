# Conveyor-bus router prototype

A pure-Python router for a grid in which any horizontal or vertical shift can
run in one AOD step, used to estimate what such an architecture would buy over
the current physical Gemini spec on the routing benchmark kernels. Two
schemes: palindrome (atoms return home after every CZ layer) and
[no fixed home](#no-fixed-home-no-return).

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
  repo's constant-jerk `MotionModel`).
- **Palindrome**: each CZ layer goes home -> CZ configuration -> home by
  replaying its forward steps in reverse, so a layer costs twice its forward
  step count. The drop-off rule above is what makes every reversed step legal.
- Atoms not in a layer never move.

`check_layer` replays every layer forward and reversed against these rules
independently of the router, and checks that each gate pair sits on one CZ
pair, no other atoms do, and the atoms end at home. Every number below passed it.

## Pipeline

1. **Layout** (`layout.py`): choose the home site of every qubit once, from
   all CZ layers. See [Layout heuristics](#layout-heuristics).
2. **Plan** (`conveyor.plan_local_search`): per layer, hill-climb over how each
   pair is served. Options are which atom moves and its route (either L-shape,
   a detour through the odd column beside it, or a detour through an empty
   row), or, with `--both`, both atoms moving to a common pair site. Starts
   from six uniform rules (control/target moves, or the left/right/upper/lower
   atom of every pair moves). Ties break on *disorder*, the number of mover
   pairs that can't share a step; without it the climb sits on plateaus where
   no single flip saves a step.
3. **Batch** (`LayerRouter`): build each step greedily as the largest legal set
   of ready legs, closing over riders and vacating atoms; `--pilot k` scores up
   to `k` candidate steps per axis by greedy rollouts. Deadlocks are broken by
   rerouting or parking a mover.
4. **Bound** (`lower_bound.py`): a lower bound on every layer, so the gap to
   optimal is measured, not guessed. See [Lower bounds](#lower-bounds).

## Results

Same kernels and CZ layers as the `pipeline_default` row of
`python/benchmarks/harness/latest_physical.csv`. Gemini time prices each move
event at its longest lane. Best layout per case, one-mover or both-move plans,
`--pilot 4` (`python3 compare_layouts.py`):

| case | layout | conveyor steps | lower bound | Gemini events | step ratio | Gemini ms | conveyor ms | time ratio |
|---|---|---|---|---|---|---|---|---|
| adder_4 | anneal_est | 14 | 14 | 16 | 0.88 | 8.1 | 12.4 | 1.53 |
| adder_64 | anneal_merge | 776 | 744 | 1472 | 0.53 | 832 | 690 | 0.83 |
| bv_70 | anneal_est | 114 | 114 | 176 | 0.65 | 102 | 101 | 0.99 |
| ghz_4 | any | 4 | 4 | 4 | 1.00 | 1.9 | 3.6 | 1.84 |
| ghz_6 | any | 6 | 6 | 6 | 1.00 | 2.9 | 5.3 | 1.83 |
| qpe_9 | any | 84 | 84 | 134 | 0.63 | 66 | 75 | 1.13 |
| steane_logical_5 | anneal_est | 6 | 6 | 12 | 0.50 | 6.2 | 5.3 | 0.87 |
| steane_physical_35 | stack, anneal_merge | 6 | 6 | 96 | 0.06 | 54 | 5.3 | 0.10 |
| trotter_rand_35 | anneal_router | 226 | 216 | 940 | 0.24 | 512 | 201 | 0.39 |
| **total** | | **1236** | **1194** | **2856** | **0.43** | **1586** | **1099** | **0.69** |

The lower bound is the one-mover bound for that layout. The both-move bound is
the same here, except adder_64 at 742. Seven of nine cases sit exactly on the
bound, so their plans are optimal for that layout. The other two are within
4.3% (adder_64) and 4.6% (trotter_rand_35). Where several layouts tie, the
table names one.

Steps fall in every case, and transport time falls wherever layers carry
several gates. The kernels that still lose on time (adder_4, ghz, qpe_9) run
one or two gates per layer: they already take the floor of 2 steps per layer,
and a step priced at the longest move (889 us) costs about 1.6x Gemini's
average move event (555 us).

## Layout heuristics

Total steps over all cases, one-mover plans:

| layout | steps | lower bound |
|---|---|---|
| `pipeline` (the shipped Gemini layout heuristic) | 2038 | 1680 |
| `rows`: breadth-first order, cut into rows, Kernighan-Lin swaps between rows | 1490 | 1308 |
| `stack`: identical interaction components stacked at the same columns | 1468 | 1302 |
| `anneal_est`: annealing on a closed-form step estimate | 1334 | 1256 |
| `anneal_merge`: the same, with rows allowed to share steps | 1242 | 1194 |
| `anneal_router`: annealing scored by the greedy router | 1262 | 1206 |

- **The layout is the dominant lever.** Changing only the layout cuts steps
  39% (2038 -> 1242). The router is within 4% of its bound everywhere; the
  shipped layout's bound alone is 1680, so no router could reach these numbers
  on it.
- **Keep pairs in one row.** A row-local pair needs one horizontal leg and no
  vertical one. On `anneal_merge`, 34 of adder_64's 455 CZs cross rows (378 on
  the pipeline layout); for trotter_rand_35 it is 84 of 300 (192).
- **Keep each row's moves in order.** Pairs that interleave ((2, 6) with
  (4, 8)) fit one step when both left atoms move right; nested pairs
  ((2, 8) with (4, 6)) never do. The estimate counts this as the fewest
  increasing chains per row.
- **Make rows identical so they share steps.** Rows whose movers sit in the
  same columns with the same shifts merge into one step, since every crossing
  then holds a mover. `stack` gets this for free on repeated blocks:
  steane_physical_35 is seven identical 5-qubit cycles, and stacking them puts
  each layer in one step, 6 steps against 96 on Gemini. `anneal_merge` rewards
  it on unstructured circuits.
- The closed-form estimate (horizontal chains per row, merged rows, plus
  vertical row-map groups) is cheap enough to anneal 20,000 moves in about a
  minute. It is optimistic (it ignores riders and deadlocks) but ranks
  layouts well enough to anneal on. Annealing is noisy: on trotter_rand_35
  one run gave 268 steps and the best of four restarts 230.

## Lower bounds

Valid for any plan in which atoms outside the layer stay put. Both bounds are
minimized over the plan choices by branch and bound (`lower_bound.py`).

1. **Departure conflicts.** Two movers at `(r1, c1)` and `(r2, c2)` with
   `r1 != r2` and `c1 != c2` make the AOD trap `(r1, c2)` and `(r2, c1)` too,
   on either axis. If an atom that stays put sits there, the two can't leave
   home in the same step (pickup), or reach their targets in the same step
   (drop-off). So the steps are at least the largest clique of conflicting
   movers.
2. **Two-leg movers.** A mover that changes row and column needs two legs.
   It departs by step `T-1` and arrives from step 2, so
   `T >= clique(two-leg movers) + 1`.
3. **Forced shapes.** When those give 1 (no pair spans rows) or 2 (some pair
   does), the plan is forced: one horizontal step, or one horizontal and one
   vertical in either order, with every leg fixed by where atoms meet. The
   check builds those steps for every choice and tests them exactly; if none
   is legal, the bound rises by one. For both-move plans it searches all pair
   sites, pruning on tone order and on atoms that stay put.

The **one-mover bound** covers plans where one atom per pair moves; the
**both-move bound** also covers plans where both do. Checked against
exhaustive breadth-first search on 600 random 3x6 instances (`exact.py`): never
above the optimum, and equal to it on 92% (one-mover) and 94% (both-move)
of them. On `anneal_merge` the old bound (2 steps per layer, 4 if any pair
spans rows) totals 990; the new one-mover bound totals 1194.

## Both atoms moving

Options: a corner meeting (one atom moves only vertically into the other's
row, the other only horizontally beside it, one leg each), or both sliding to
a free pair site in either atom's row.

| layout | one-mover | both-move | pairs where both moved | one-mover bound | both-move bound |
|---|---|---|---|---|---|
| pipeline | 2038 | 2028 | 23 | 1680 | 1674 |
| anneal_merge | 1242 | 1238 | 2 | 1194 | 1192 |
| anneal_router | 1262 | 1258 | 2 | 1206 | 1202 |

It helps a little, almost only on trotter_rand_35, and the bounds say not much
more is available: on the annealed layouts the both-move bound is within 2% of
the one-mover bound in every case. On tiny sparse grids it beats one-mover in
about 6% of instances. On optimized layouts most pairs share a row whose pair
sites are full, and few pairs cross rows, which is where the corner meeting
pays.

## No fixed home (no-return)

Atoms don't go back after a CZ layer: each layer starts from the configuration
the previous one left, and only the moves into the layer's CZ configuration
are paid (`no_return.py`). The rules:

- **Accidental CZs.** Every pair of the layer ends on one CZ pair site, and no
  other pair site holds two atoms, the same rule as the repo's
  `EntanglingConstraintGoal`. A pair left from an earlier layer must be broken
  up unless it is a gate again. That can force atoms outside the layer to move
  ("evictions").
- **Drop-off rule.** Palindrome needed the strict drop-off rule only so the
  return trip stays legal. Without returns, only the sites atoms land on must be
  free. Both rules are reported (`Grid.strict_dropoff`).

The planner:

- **Pairs:** a hill-climb per layer. A pair that is already together stays.
  Otherwise one atom joins the other where it is, or (`both`) the two meet on a
  corner or a free pair site.
- **Evictions:** placed greedily, home first, else the nearest site with an
  empty pair site.
- **Score:** the router, plus `lookahead` times the closed-form estimate of the
  next layer from the configuration the plan leaves.
- **Lazy return:** the starting layout stays as a home that atoms need not
  return to. A plan may also have a pair meet at a home slot (the palindrome
  meeting) and send displaced idle atoms home, and those returns share steps
  with the layer's other moves.

Pure no-return lets the configuration drift into disorder. trotter_rand_35
spread over four rows and both column parities, and its steps serialized
(193 steps). Lazy return keeps the layout's structure and took it to 137.

Best setting per case (`python3 run_no_return.py`), strict drop-off rule,
against Gemini's no-return strategies (`rust_receding_horizon`,
`rust_loose_goal`) and the palindrome results above:

| case | conveyor no-return | relaxed drop-off | no-return bound | conveyor palindrome | Gemini receding horizon | Gemini loose goal | Gemini palindrome |
|---|---|---|---|---|---|---|---|
| adder_4 | 6 | 6 | 6 | 14 | 12 | 14 | 16 |
| adder_64 | 584 | 542 | 255 | 776 | fails | fails | 1472 |
| bv_70 | 40 | 40 | 36 | 114 | 78 | 81 | 176 |
| ghz_4 | 2 | 2 | 2 | 4 | 3 | 3 | 4 |
| ghz_6 | 3 | 3 | 3 | 6 | 7 | 7 | 6 |
| qpe_9 | 26 | 26 | 26 | 84 | 47 | 46 | 134 |
| steane_logical_5 | 3 | 3 | 3 | 6 | 8 | 6 | 12 |
| steane_physical_35 | 4 | 4 | 3 | 6 | 69 | 85 | 96 |
| trotter_rand_35 | 123 | 127 | 36 | 226 | fails | fails | 940 |
| **total** | **791** | **753** | 370 | **1236** | | | **2856** |

Both Gemini no-return strategies fail to compile adder_64 and trotter_rand_35:
an idle atom is left on a pair site whose other half is occupied. On the
seven cases they compile, they need 224 (receding horizon) and 242 (loose
goal) moves. The conveyor needs 84 steps there, 0.57x and 0.55x their
transport time at 889 us a step. Over all nine cases, no-return conveyor time
is 703 ms: 0.64x the conveyor palindrome (1099 ms) and 0.44x Gemini's
palindrome (1586 ms). Against Gemini's no-return strategies only ghz_4 is
slower (1.8 ms against 1.4 ms).

- **Without returns the step count drops most where layers share atoms.**
  qpe_9 goes from 84 (palindrome) to 26 and bv_70 from 114 to 40: one atom
  meets a series of partners and never goes home. Five cases sit on the bound.
- **Lazy return matters on the big circuits**, and both-move options matter
  more than under palindrome (trotter_rand_35 137 -> 124, adder_64 613 -> 589).
  Drifted configurations leave free corners and pair sites to meet on.
- **The relaxed drop-off rule is worth about 7% on adder_64** and nothing
  elsewhere. trotter_rand_35 even comes out 4 steps worse under it: the
  greedy planner lands on a different path.
- **The bound is weak.** It counts only layers that must move something: those
  with a new pair, or an old pair that must be broken up. A trajectory-level
  bound would have to range over every earlier choice, so the gap on adder_64
  and trotter_rand_35 is unmeasured.

## Earlier results (shipped layout)

With the pipeline's own layout, the first version of the router reached 2060
steps (0.72x Gemini) but 1.15x Gemini's transport time. Its horizontal steps
almost never spanned two rows, because packed home rows put parked atoms at
the crossings. Requiring one tone parity per step cost +4%. A checkerboard
layout with naive re-seating made things worse: it freed crossings but
scattered interacting qubits.

## Reproducing

```bash
uv run python prototypes/conveyor/extract_layers.py   # layers.json (repo env)
uv run python prototypes/conveyor/baseline_time.py    # baseline_time.json (repo env)
cd prototypes/conveyor
python3 make_layouts.py --seeds 4                     # layouts.json (~30 min)
python3 compare_layouts.py                            # tables above
python3 run.py --layout anneal_merge --pilot 4 --both # one layout, details
python3 run_no_return.py                              # no-return (~10 min)
```

## Files

- `conveyor.py`: model, step legality, router, planners and checker.
- `layout.py`: layout heuristics and the closed-form step estimate.
- `lower_bound.py`: the lower bounds.
- `no_return.py`: no-return planner (evictions, lazy return, lookahead),
  sequence checker and its bound.
- `exact.py`: breadth-first optimum for tiny layers, to validate bounds.
- `run.py`, `compare_layouts.py`, `make_layouts.py`, `run_no_return.py`:
  drivers.
- `layers.json`, `layouts.json`, `baseline_time.json` (now with the no-return
  Gemini strategies), `compare_layouts.json`, `no_return.json`: inputs and
  cached results.
- `extract_layers.py`, `baseline_time.py`: need the repo environment;
  everything else is plain `python3`, stdlib only.
- `test_conveyor.py`: `uv run python -m pytest prototypes/conveyor --rootdir prototypes/conveyor`.
