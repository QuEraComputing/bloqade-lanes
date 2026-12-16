# Exact SAT formulation of lane-based routing

Status: **research note, 2026-12-15.** Code: `python/benchmarks/sat_routing/`.
Tests: `python/tests/benchmarks/test_sat_routing.py`.

The question: what is the exact combinatorial problem the routing search
solves, how hard is it, and which of its constraints make it hard? This note
answers by writing the problem down as a SAT formula that is exact with respect
to the validator's rules, then studying that formula in theory and on the
small architectures in the fixture set.

Summary of findings:

1. **The formula is small; the problem is not.** For a horizon of `T` shots the
   CNF has `O(T · (n·|Λ| + Σ_k |X_k|·|Y_k|))` clauses (`n` atoms, `|Λ|` lanes,
   `X_k × Y_k` the source grid of bus group `k`). The AOD rectangle is what
   makes this polynomial: a shot is the product of the columns and rows it
   drives, so `|X_k| + |Y_k|` tone variables stand for all
   `(2^|X_k| − 1)(2^|Y_k| − 1)` rectangles of a group.
2. **Feasibility is easy; optimality is hard.** Whether a target is reachable
   at all is a pebble-motion question, decidable in polynomial time. Minimising
   the number of shots is NP-complete over the class of ArchSpecs. It stays
   NP-hard with two lockstep site buses on one grid-shaped word and an AOD
   capacity of 1×1 (§4). For uncapped Gemini-like specs it is open. Routing
   there contains a biclique toggle game whose value lies between two NP-hard
   numbers, and optimal plans can require moving atoms back (§4.1).
3. **Size is not the obstacle; horizon is.** CDCL effort grows about 4× per
   extra shot of horizon. On both 16- and 32-site test archs the exact method
   stops at roughly 7–8 atoms and `T* ≈ 10`, on formulas of only 10–25 k
   clauses. Refutations (`F(T)` unsatisfiable for `T < T*`) take about half
   the time. Tightening the AOD tone cap makes it markedly harder, not
   easier (§5).

---

## 1. The problem, as the code defines it

Everything below is read off the code, not the hardware. The rules are the
ones `ArchSpec::check_lanes`, `AtomStateData::validate_moves` and the search
model enforce. The rule labels are the exhaustive generator's
(`crates/bloqade-lanes-search/src/generators/exhaustive.rs`).

**State.** A configuration places `n` atoms on distinct locations
`(zone, word, site)`. Some locations are *blocked*: they hold immovable
obstacles.

**Lane.** A directed edge `src → dst` between locations, defined by one bus
(site, word or zone bus) in one direction. Every bus lane exists in both
directions, so the lane graph is symmetric.

**Shot.** One AOD operation: a set of lanes executed simultaneously. A shot is
valid when:

| Rule | Statement | Enforced by |
|---|---|---|
| S1, S2, S4 | every lane is a valid address of the spec, no duplicates, bus membership | `check_lane`, `check_lane_group_membership` |
| **S3** | all lanes share `(move_type, zone_id, bus_id, direction)`: one *bus group* | `check_lane_group_consistency` |
| **S5** | the lanes' source positions form a complete grid (the Cartesian product of their distinct x and y values), and so do the destinations | `check_lane_group_geometry` |
| D1 | an atom at the source of a lane in the shot moves along it; lanes with empty sources are *fillers* | `validate_moves` |
| **D2** | every destination is empty, or its occupant leaves on another lane of the same shot (conveyor chain); fillers included | `validate_moves` |
| D3 | no two lanes share a destination | `validate_moves` (implied by bus validation) |
| **B1** | a blocked site is never a lane source and never vacates | search model |
| B2 | at least one atom moves | search model |
| **B3** | at most `aod_capacity.x` distinct source columns and `.y` rows | search model (`AodCapacity::admits`) |

**Routing problem.** Given an initial configuration, a target location for
each atom (optionally only for some atoms), and the blocked set: find the
fewest shots that reach the target. This is `TargetSolver.solve` with the
`AllAtTarget` goal and `UniformCost`.

### 1.1 Structural facts the formulation relies on

These are properties of the model, each checked rather than assumed.

* **A shot is a rectangle of cells.** Lay a bus group's lanes out by source
  position: its distinct source x values are the group's *columns* `X_k`, its
  distinct source y values its *rows* `Y_k`. By S5, a valid shot drives a
  column set `X' ⊆ X_k` and a row set `Y' ⊆ Y_k` and contains exactly the
  lanes on the cells `X' × Y'`, each of which must hold a lane. This holds
  given two properties of the group, which `RoutingModel.from_arch` checks:
  **P1**, no two lane sources share a position; and **P2**, the
  source → destination map is separable (a source column maps to one
  destination column, and a source row to one destination row). Under P2 the
  destination set of `X' × Y'` is `f_x(X') × f_y(Y')`, so the
  destination-side grid check of S5 can never fail. Every bundled and fixture
  spec satisfies both. The test suite also confirms by power set that the
  lane subsets `check_lanes` accepts are exactly these products.
* **Full grids.** On every fixture spec and both Gemini specs, *every* cell of
  every group's source grid holds a lane (`grid_cells == lanes` in
  `RoutingModel.summary()`). The static rectangle rule therefore constrains
  nothing on these specs: any column set times any row set is a legal
  rectangle. Holes appear only where a lane touches a blocked site.
* **One hop per shot.** A shot moves each atom along at most one lane. So the
  lane-graph distance `d(u, v)`, with blocked sites removed, is an exact lower
  bound on the shots an atom needs, whatever the other atoms do.
* **Mover-tight shots.** Dropping from a valid shot every column and every row
  that holds no moving atom leaves a valid shot with the same effect. Fillers
  are never needed, because a chain's successor is itself a mover and so keeps
  its own column and row.
* **Shots serialise.** By D2 and per-bus acyclicity (rotations are rejected by
  `ArchSpec::validate`), the movers of a shot form disjoint chains. Executing
  each chain head-first, one lane at a time, reaches the same configuration,
  and every single lane into an empty site is itself a valid 1×1 shot.

---

## 2. The formula `F(T)`: "at most `T` shots"

Bounded-horizon planning: states `t = 0..T`, shots `s = 0..T−1`, shot `s`
taking state `s` to `s + 1`.

### 2.1 Variables

| Variable | Meaning |
|---|---|
| `A[q,v,t]` | atom `q` is at location `v` at time `t` |
| `O[v,t]` | location `v` is occupied at time `t` |
| `S[k,s]` | shot `s` draws from bus group `k` |
| `C[k,i,s]` | shot `s` drives source column `i` of group `k` (an x tone) |
| `R[k,j,s]` | shot `s` drives source row `j` of group `k` (a y tone) |
| `L[ℓ,s]` | lane `ℓ` is in shot `s` |
| `U[v,s]` | the occupant of `v`, if any, leaves `v` in shot `s` |
| `I[s]` | shot `s` is idle |

For lane `ℓ`, write `src ℓ`, `dst ℓ`, its group `k(ℓ)` and its cell
`(col ℓ, row ℓ)`. Write `succ(ℓ)` for the lane of the same group leaving
`dst ℓ`, if there is one. Because a bus is a function, there is at most one.

### 2.2 Constraints

| # | Family (code name) | Clauses | Rule |
|---|---|---|---|
| 1 | `init`, `goal` | `A[q, init_q, 0]`, `A[q, goal_q, T]` | |
| 2 | `occupancy` | `A[q,v,t] → O[v,t]` | |
| 3 | `atom_amo` | `AMO_v A[q,v,t]` for `t ≥ 1` | |
| 4 | `tone_link` | `C[k,i,s] → S[k,s]`, `R[k,j,s] → S[k,s]` | |
| 5 | `nonempty` | `S[k,s] → ∨_i C[k,i,s]`, `S[k,s] → ∨_j R[k,j,s]` | |
| 6 | `one_group` | `AMO_k S[k,s]` | S3 |
| 7 | `hole` | `¬C[k,i,s] ∨ ¬R[k,j,s]` for each cell with no lane, or whose lane leaves or enters a blocked site | S5, B1, D2 on obstacles |
| 8 | `lane_def` | `L[ℓ,s] ↔ C[k(ℓ), col ℓ, s] ∧ R[k(ℓ), row ℓ, s]` | S5 (the rectangle is a product) |
| 9 | `capacity` | `Σ_i C[k,i,s] ≤ c_x`, `Σ_j R[k,j,s] ≤ c_y` | B3 |
| 10 | `vacate_def` | `U[v,s] ↔ ∨_{src ℓ = v} L[ℓ,s]` | |
| 11 | `move` | `A[q, src ℓ, s] ∧ L[ℓ,s] → A[q, dst ℓ, s+1]` | D1 |
| 12 | `frame` | `A[q,v,s] ∧ ¬U[v,s] → A[q,v,s+1]` | |
| 13 | `destination` | `L[ℓ,s] ∧ O[dst ℓ, s] → L[succ(ℓ), s]` (last literal dropped if no `succ`) | D2 |
| 14 | `idle` | `I[s] ↔ ¬∨_k S[k,s]`, `I[s] → I[s+1]` | symmetry breaking |

Cardinality constraints (3, 6, 9) use the sequential-counter encoding
(pairwise below five literals).

**Not encoded, deliberately.** S1, S2, S4 and D3 hold by construction, since
the model only contains the spec's own lanes and each group's destinations are
checked distinct. B2 is dropped: a shot that moves nothing leaves the state
unchanged, so it never appears in a plan of minimal length.

### 2.3 Why it is exact

*Soundness.* Fix the tone variables `S, C, R` of every shot. Then (8) fixes
`L` and (10) fixes `U`. By induction from (1), (11) and (12) force the
location the execution model gives each atom at `t + 1`, and (3) makes it the
only one, so `A` is exactly the executed state. (2) makes `O` cover the real
occupancy. An `O` that is spuriously true only adds constraints. With `O`
exact, (13) is D2 verbatim: within the selected group, the occupant of
`dst ℓ` leaves in this shot iff `succ(ℓ)` is in the shot. (7) and (9) are S5,
B1 and B3.

*Completeness.* A valid plan of at most `T` shots, padded with idle shots at
the end and with `O` set to the true occupancy, satisfies every clause.

So `F(T)` is satisfiable iff a plan of at most `T` shots exists. `F` is
monotone in `T`, and the optimum is
`T* = min { T : F(T) satisfiable }`. `solve_optimal` searches upward from
`LB = max_q d(init_q, goal_q)`. The first satisfiable `T` is optimal, either
by the bound (if `T = LB`) or because `F(T − 1)` was refuted.

### 2.4 Pruning that preserves the optimum

* **Distance domains.** `A[q,v,t]` exists only where
  `d(init_q, v) ≤ t` and `d(v, goal_q) ≤ T − t` (one hop per shot).
* **Tight tones.** In shot `s`, only columns and rows containing a cell that
  some atom can occupy at `s` get tone variables, and a group with no such
  cell gets no `S` variable (mover-tight shots).
* **Relevant lanes.** `L[ℓ,s]` exists only if `src ℓ` or `dst ℓ` can be
  occupied at `s`. Other lanes in a driven rectangle are inert fillers; their
  cells still pass through (7).
* **Idle shots last** (14).

`test_pruning_and_redundancy_options_keep_the_optimum` checks each of these
against the unpruned formula.

### 2.5 Worked example

`chain_with_siding` has a site bus carrying `s0 → s1` and `s1 → s2` in each
word. Atoms on `w0s0` and `w0s1` targeting `w0s1` and `w0s2` need one shot:
drive column `{x(s0), x(s1)}` and row `{y(w0)}` of group `site0:fwd`. Clause
(13) for lane `s0 → s1` reads `L[s0→s1] ∧ O[w0s1] → L[s1→s2]`, which is
satisfied because both cells are in the rectangle. If the atom on `w0s1`
must stay instead, (13) forbids `s0 → s1` outright. The plan then detours
through word 1 or shuffles that atom out and back, and the optimum rises from
2 to 4 (`test_a_parked_atom_forces_a_longer_route`).

### 2.6 Placement and routing together: the CZ-pair goal

For a CZ stage the router does not need a fixed target for each atom. Each CZ
pair must end in *some* entangling slot: for an entangling word pair
`(w_a, w_b)` of a zone and a site `s`, the two locations `(zone, w_a, s)` and
`(zone, w_b, s)`, in either order. Choosing the slot is placement, so solving
with this goal does placement and routing at once. The goal is the one the
Rust search uses (`EntanglingConstraintGoal`), including its spectator rule:
two atoms in no pair may not end in one slot, an accidental CZ.

`RoutingInstance(pairs=...)` replaces the goal clauses at `t = T`:

| # | Family | Clauses |
|---|---|---|
| 15 | `pair_goal` | `Y[p,σ,o] → A[a, x, T]`, `Y[p,σ,o] → A[b, y, T]` for pair `p = (a, b)`, slot `σ = {x, y}` and order `o`; then `∨_{σ,o} Y[p,σ,o]` |
| 16 | `spectator` | `A[q, u, T] → SO[u]` for each spectator `q`; `¬SO[u] ∨ ¬SO[v]` for each slot `{u, v}` |

Pairs cannot share a slot, because locations hold one atom each. Pruning stays
exact:

* **Pair-aware final domains.** Atom `a` of pair `(a, b)` may end at `x` only
  if some slot `{x, y}` has `d(a, x) ≤ T` and `d(b, y) ≤ T`. Its target-side
  distance is the distance to that set.
* **Lower bound.** Start the horizon search at
  `max over pairs of min over slots and orders of max(d(a, x), d(b, y))`.

Fixed targets, pairs and free atoms can be mixed in one instance. Against the
BFS oracle (successors decided by `validate_moves`, goal checked with
`ArchSpec.get_cz_partner`), the optimum agreed on all 210 random instances
across 7 architectures. Those included spectators, blocked sites, a 2×1 cap
and stages where no slot is reachable.

### 2.7 Lookahead: the next CZ layer in the same formula

Optimising one CZ layer at a time can leave the atoms in a placement that
makes the next layer expensive. The fix is the receding horizon:
`RecedingHorizonCzPlacement` does this heuristically, and the same idea has
an exact version here. `RoutingInstance(pairs=now, next_pairs=nxt)` asks for
both layers in one formula:

| # | Family | Clauses |
|---|---|---|
| 17 | `cz_time` | `∨_τ Z[τ]` over `τ` from the current layer's distance bound to `T` (or to `first_cz_by`) |
| 18 | `pair_goal`, `spectator` at `τ` | clauses 15 and 16 for the current layer at step `τ`, each with `¬Z[τ]` added (in force only when `Z[τ]` holds) |
| 19 | `pair_goal`, `spectator` at `T` | clauses 15 and 16 for the next layer |

The current layer's CZ happens at a step the solver chooses. The next layer
must hold at the end, and `T` counts shots over both layers, so minimising
`T` lets layer 1 run longer when that makes layer 2 cheaper.

* `EncodingOptions(first_cz_by=t)` caps the CZ step. With `t` set to layer
  1's own optimum, the result is *lexicographic*: layer 1 stays optimal, and
  among its optimal end states the solver takes the one best for layer 2.
* Plans report the CZ step in `Plan.milestones`. `replay` checks the current
  layer at that step and the next at the end.
* The BFS oracle treats the CZ as a free event that can fire at any state
  where the current layer is placed. The optimum agreed with it on all 120
  random two-layer instances checked.

In use, this is a receding horizon: solve layers `k` and `k+1` jointly, commit
the first `Z[τ]` shots, then solve `k+1` and `k+2` from the committed state.

---

## 3. Encoding size

Per shot, before pruning (`n` atoms, `|V|` locations, `|Λ|` lanes, `K` groups):

| Family | Variables | Clauses |
|---|---|---|
| state `A`, `O` | `n·\|V\| + \|V\|` | `occupancy`, `frame`: `2n·\|V\|`; `atom_amo`: `O(n·\|V\|)` |
| tones `S`, `C`, `R` | `K + Σ_k (\|X_k\| + \|Y_k\|)` | `tone_link`, `nonempty`, `one_group`: `O(Σ_k (\|X_k\|+\|Y_k\|))` |
| lanes `L`, `U` | `\|Λ\| + \|V\|` | `lane_def`: `3\|Λ\|`; `vacate_def`, `destination`: `O(\|Λ\| + \|V\|)` |
| transitions | | `move`: `n·\|Λ\|` (ternary) |
| holes | | `≤ Σ_k \|X_k\|·\|Y_k\| − \|Λ\|` (zero on full grids) |
| capacity | `O(Σ_k (\|X_k\| c_x + \|Y_k\| c_y))` | same order |

Total: `O(T · (n·|Λ| + Σ_k |X_k|·|Y_k|))`. That is linear in the horizon,
the atom count and the lane count. `move` dominates once `n` is more than a
few.

A representative breakdown: `gate_4x2_s4_hypercube` (32 locations, 160
lanes, 10 groups of up to 8 columns × 4 rows), 8 atoms, `T = 6`:

| | variables | clauses | literals |
|---|---:|---:|---:|
| pruned (default) | 2,758 | 10,045 | 23,852 |
| unpruned | 5,304 | 21,307 | 54,004 |

Pruned clause mix: `move` 2,600, `lane_def` 2,487, `atom_amo` 1,376,
`vacate_def` 930, `destination` 750, `occupancy` 528, `frame` 520,
`tone_link` 491, and the rest under 160 each.

For contrast, an explicit-state search branches over every valid shot. On
these specs that is up to `Σ_k (2^|X_k| − 1)(2^|Y_k| − 1)` rectangles per
configuration (4,410 for this spec; 156,828 for the Gemini physical spec),
minus those the occupancy rules reject.
The SAT encoding never enumerates them: the rectangle is a product, and a
product is a conjunction (8).

---

## 4. Complexity

Write ROUTE for the decision problem "given an ArchSpec, an instance and `T`,
is there a plan of at most `T` shots?"

**Feasibility is polynomial.** By §1.1 (shots serialise, single lanes are
valid shots), the configurations reachable by shots are exactly those
reachable by moving one atom at a time along a lane into an empty site. That
is labelled pebble motion on the lane graph with blocked vertices deleted.
When every atom has a target, Kornhauser, Miller and Spirakis (FOCS 1984)
decide its feasibility in polynomial time and show that `O(|V|³)` moves
suffice when it is feasible.
The SAT formulation cannot certify infeasibility on its own unless some
target is graph-unreachable (`solve_optimal` returns `unreachable` in that
case). A connected but infeasible instance runs to `horizon_exhausted`.

**ROUTE is in NP.** A plan is a certificate checkable shot by shot in
polynomial time, and by the bound above an optimal plan has polynomially many
shots, even if `T` is given in binary.

**ROUTE is NP-hard over ArchSpecs.** Two reductions, from shortest-solution
problems for sliding-token puzzles:

* *Arbitrary graphs.* Given a graph `G` with labelled tokens and one blank,
  build one zone, one word with a site per vertex, and one single-entry site
  bus `[u] → [v]` per edge. Every group then holds one lane, so every shot
  moves one token along one edge into the blank. Minimum shots equals minimum
  moves in Goldreich's graph-generalised 15-puzzle, which he proved NP-hard
  to minimise.
* *Grid with lockstep buses and a 1×1 AOD.* One word of `m × m` sites on a
  grid, with two site buses, "shift right by one column" and "shift down by
  one row". Each is a single rectangle-to-rectangle map, a legal conveyor bus.
  With `aod_capacity = (1, 1)` every shot moves one atom to a grid neighbour,
  so with `m² − 1` atoms this is the `(m² − 1)`-puzzle. Ratner and Warmuth
  (1990) proved finding its shortest solution NP-hard.

Both constructions pass `ArchSpec::validate`. For `m = 3` the SAT solver
routes random 8-puzzle scrambles optimally (`T* = 17` in two seeds checked),
and the lane graph `RoutingModel` extracts is exactly the 3×3 grid graph. A
scramble of odd parity has no solution. SAT cannot see that: it refuted
horizons 3 through 30 one by one (244 s) without ever certifying
infeasibility, whereas a parity argument (or, in general, the pebble-motion
feasibility test) decides it immediately.

So minimum-shot routing is NP-complete. The second reduction shows the
hardness does not depend on exotic buses: it already holds for two lockstep
buses once the AOD tone cap removes parallelism.

**Even one shot is hard to choose well.** On a bus whose destinations are
never its own sources (every bundled spec), D2 says no driven cell may land on
an atom. Take a word bus between two words whose sites form an `a × b` grid.
Put an atom on every source, and put an atom on the destination of cell
`(i, j)` exactly when `(i, j)` is *not* an edge of a given bipartite graph
`H ⊆ [a] × [b]`. A valid shot is then a biclique of `H`, and the atoms it moves
are its edges. So "the shot that moves the most atoms" is maximum edge
biclique, which Peeters (2003) proved NP-complete. This construction is
checked against `validate_moves` on random graphs (all 20 agree). It is why
move generators such as `ops/aod_grid.rs` grow rectangles greedily instead of
searching for the best one. The SAT encoding sidesteps the issue rather than
solving it separately: it never commits to a "best" shot, only to some shot
per step that admits a complete plan.

**What is open.** Neither reduction says anything about uncapped shots on
Gemini-like specs. There the parallelism is exactly what the rectangle buys,
and a reduction would have to control which atoms a rectangle picks up. I
know of no hardness result for that case. The empirical sections measure it
instead.

**Where the difficulty comes from.** On full-grid specs the rectangle rule is
free (no hole clauses), so the coupling that makes shots hard to choose is
D1 together with D2:

* driving a column and a row moves every atom under them, wanted or not
  (`move` and `frame`);
* no driven lane may land on an atom that stays (`destination`).

A tone choice that moves the atoms you want while not moving, or not landing
on, the ones you don't is a biclique-like condition on the occupancy pattern.
That condition is what the solver searches over, and B3 tightens it further.

### 4.1 Gemini-like specs: a reduction, and a counterexample to the obvious finish

This is an attempt to settle the open case. The approach is not yet a proof,
but it ruled out the natural way of finishing one. Code:
`python/benchmarks/sat_routing/hardness.py`; tests:
`python/tests/benchmarks/test_sat_routing_hardness.py`.

**The structure.** The physical spec has 5 rows. Each row holds two home words
(`4r`, `4r+2`) and two partner words (`4r+1`, `4r+3`), with 8 sites per word
along x. Its connectivity is:

* three site buses forming a hypercube on the site index, acting in lockstep
  on every partner word;
* word buses from every home row to every partner row, one bus per row
  offset: bipartite all-to-all;
* one partner-to-partner bus per row, and four site-mapped home-to-partner
  buses.

Call the family with `2^k` sites per word and `R` rows *Gemini-like*.

**Reduction to a toggle game.** Fix site bus `b` and block everything except
chosen sites of the partner words:

* in words `4r+1`, keep only sites whose bits other than `b` have even parity;
* in words `4r+3`, keep only sites whose bits other than `b` have odd parity.

Then no other hypercube edge and no partner-to-partner lane joins two kept
sites. Blocking the home words removes every row-changing lane. What remains is
the bit-`b` matching on about `2^(k−1)` columns × `R` rows.

Now take any bipartite graph `H` on those columns and rows. Put an atom on the
source of each edge cell, target it at the cell's destination, and block both
ends of every other cell. Routing is then exactly this game: a forward shot moves
a biclique of uncrossed edges across, and a backward shot moves a biclique of
crossed edges back. Write `f(H)` for its minimum length. On the physical spec
(`k = 3`, a 4 × 5 game), the routing optimum equals `f(H)` on all 25 random
graphs checked.

**Sandwich.** `bc(H) ≤ f(H) ≤ bp(H)`, the biclique cover and partition numbers.
A forward-only plan is a partition. Conversely, the shots holding each edge's
last forward move cover `H`. Both bounds are NP-hard to compute: cover by
Orlin (1977), partition by Jiang and Ravikumar (1993). So `f = bp` would finish
the proof.

**`f = bp` is false.** It held on every graph up to 3 × 4 (all 4,095) and on 859
random graphs up to 4 × 5. The natural lemma `bp(X \ B) ≤ bp(X) + 1` (one
backward move costs at most one piece) fails on a pinwheel tiling of a 3 × 3
block `B`: `bp` goes from 5 to 8. Building on that, `double_pinwheel()` takes
two different pinwheel tilings of the same core, each piece extended by a
private column and row. It has 47 edges, with:

* `bc = 10`;
* `f = 11`: forward one tiling, pull `B` back, forward the other;
* `bp = 13`, exact by integer programming.

On a spec with two 13 × 13 words joined by one word bus, the routing SAT proves
the optimum is 11. The plan replays through `validate_moves` and contains a
backward shot: the 9 core atoms cross, return, and cross again.

So **an optimal plan can require moving atoms back**. Any plan in which each
atom moves only once costs two more shots here. This also matters for move
generators that never move a resolved atom.

**What remains open.** The routing value is sandwiched between two NP-hard
quantities, but not equal to either. Three ways to finish:

* **A gap reduction.** Find instances whose YES case has a small *partition*
  and whose NO case has no small *cover*. Chalermsook, Heydrich, Holm and
  Karrenbauer (2014) claimed that gap for partition, but the authors later
  acknowledged the claim was wrong; their cover result stands.
* **A restricted class.** Find a graph class on which backward moves provably
  never help and partition stays NP-hard.
* **Emulate a 1 × 1 cap.** Block so that each bus group keeps at most one usable
  cell per row and per column. Then every shot is a single lane, and the
  (m² − 1)-puzzle can be embedded. The all-to-all rows make the required
  sparse, induced embedding the hard part.

A related problem, depth-optimal addressing of 2-D arrays with row and column
controls, has been cast as exact binary matrix factorization (arXiv
2401.13807). That is the forward-only, partition side of this game.

**Columns versus rows.** In this reduction both have to grow. If `H` has only `a`
columns, rows with equal neighbourhoods behave identically in the game, so
`H` collapses to at most `2^a` row types and `f(H)` is a constant-size
computation. The same holds with columns and rows swapped. Hardness through
bicliques therefore needs `min(columns, rows)` to be unbounded.

### 4.2 Two growing families: hypercube grids and shift grids

`families.py` builds two families of `R × C` grids in one zone. Word `c` is
column `c`, and its site `r` is row `r`. Columns `(2c, 2c+1)` are entangling
word pairs, so a CZ slot is two horizontally adjacent sites in one row. Every
bus is lockstep over the whole grid and runs both ways.

* **H (hypercube):** one site bus per bit of the row index and one word bus
  per bit of the column index, each flipping that bit. `R` and `C` are powers
  of two.
* **S (shifts):** one site bus per vertical shift `d` and one word bus per
  horizontal shift. These are conveyor buses (source and destination ranges
  overlap).

Both pass `ArchSpec::validate`. Their structure has closed forms, checked
against `RoutingModel` up to 16 × 16:

| | lanes | bus groups | diameter | shots per configuration | tone variables per step |
|---|---|---|---|---|---|
| H | `N log₂ N` | `2 log₂ N` | `log₂ N` | `≈ 2^(1.6(R+C))` | `O((R + C) log N)` |
| S | `N (R + C − 2)` | `2 (R + C − 2)` | 2 | `≈ 2^(2(R+C))` | `O((R + C)²)` |

Grids are full (every cell of every group holds a lane). The SAT encoding's
size per step is `O(n N log N)` on H and `O(n N (R + C))` on S, polynomial,
while explicit search branches over a number of shots exponential in `R + C`.

**Bus ordering costs only `O(log N)` shots on both.**

* **H.** An atom needs one flip, in a fixed direction, for each bit where its
  row or column differs from its target. Only that bit's bus supplies it, and
  flips commute. So the bus-schedule relaxation (§5.7) is exactly the number
  of distinct needed (axis, bit, direction) flips, at most `2 log₂ N`, in
  closed form (`hypercube_bus_bound`). The tests check it against the
  relaxation SAT.
* **S.** A displacement `dx > 0` is a sum of distinct powers of two. Shifting
  right by those powers in increasing order keeps the partial sums inside the
  grid. So for every instance the relaxation is at most
  `2⌈log₂ R⌉ + 2⌈log₂ C⌉`. When all displacements occur, there are
  `(2R−1)(2C−1)` subsequence sums to realise, so it is at least about
  `log₂ N + 2`.

So on these families ordering is cheap, unlike Gemini (§5.7). There each
atom needs its own row-offset bus and the relaxation grows with the atom
count. Any shots beyond the bound come from spatial conflicts: a rectangle
sweeping up atoms that should stay, occupied destinations, and swaps that
need a detour.

**What this means for hardness.** Neither family has a hardness proof or a
polynomial algorithm, but they differ:

* **H contains the toggle game of §4.1.** Keep source columns with bit `b`
  clear and even parity in their other bits, keep rows of even parity, and
  block everything else. Then the only lanes between kept sites are bit `b`'s
  column matching. So any bipartite graph of about `C/4 × R/2` embeds, and
  the routing optimum is its toggle value (checked on random graphs, with no
  extra lanes). Routing on H with obstacles is therefore at least as hard as
  the toggle game, and NP-hard if the game is. The single best shot is a
  maximum edge biclique on H as well. All of H's possible hardness sits in
  spatial packing, since its ordering part is trivial.
* **On S, choosing the schedule is quasi-polynomial.** Horizontal and
  vertical shots act on independent coordinates, so the bus-schedule
  relaxation splits into two problems, one per axis. Each asks for the
  shortest sequence of signed shifts such that every atom's displacement is
  a subsequence sum, with partial sums staying in the grid. A binary
  schedule shows an optimum of length at most `2⌈log₂ C⌉` (or
  `2⌈log₂ R⌉`), so trying every sequence over the `2C` possible shifts
  costs `C^O(log C)`. Checking one sequence is a polynomial DP over columns.
  Hence the relaxation is computable in `N^O(log N)` time. Whenever atoms do
  not obstruct each other, so that any set of atoms can take a shift in one
  shot, routing on S *is* that relaxation. In that regime it is not NP-hard
  unless NP has quasi-polynomial algorithms, which would contradict the
  exponential-time hypothesis. Any NP-hardness of S has to come from atoms
  obstructing each other.
* **S resists both gadgets.** Every two sites in a row, or in a column, are
  joined by some shift, so no bus group can be isolated. Thinning the kept
  sites until no row or column holds two unrelated ones leaves only paths and
  cycles, on which token sliding is easy. I found no route to hardness. S
  plausibly is easier, but nothing here proves it.
* **Neither result reaches low fill without obstacles.** The embedding blocks
  almost every site, and blocked sites are immovable atoms. For half filling
  and no obstacles both families are open. The evidence of §5.11 points the
  other way: wherever the optimum could be computed, it was the `O(log N)`
  ordering bound or one more.

**An implied constraint for H.** At horizon `T = T_bus` there are exactly as
many steps as needed flips, and each must appear. So every step is a needed
group, each used once, and no other group is used. Adding that
(`EncodingOptions.required_groups`) loses no plan, and at larger horizons
"each needed group at least once" remains implied.

---

## 5. Empirical study

Setup: CaDiCaL 1.9.5 through PySAT, one solver per horizon, a 60 s limit per
SAT call and a 180 s budget per instance. Instances place `n` atoms on
distinct random locations with distinct random targets (targets may be where
other atoms start), plus optional blocked sites. Five seeds per point unless
stated. Times are wall-clock on a shared 4-core container with four
instances solved in parallel, so read them as orders of magnitude.
Everything except time is deterministic per seed. Every plan returned,
including the heuristic strategies' plans, was replayed through
`validate_moves`.

The raw instance tables are in `python/benchmarks/sat_routing/results/`.
`python -m benchmarks.sat_routing.summarize --out
python/benchmarks/sat_routing/results` regenerates the tables below from
them, except §5.2, which came from a one-off run. The runner now records
those plan-shape columns for every instance it solves.

### 5.1 SAT versus explicit-state search

BFS over configurations, with successors decided by the validator, against
SAT on the same instances (three seeds):

| arch | atoms | T* | BFS states (+ = capped) | branching | BFS (s) | SAT (s) |
|---|---|---|---|---|---|---|
| 1x4_s3 | 2 | 2, 3, 3 | 28, 40, 66 | 8.63 | 0.0093 | 0.0022 |
| 1x4_s3 | 3 | 5, 6, 4 | 1051, 1031, 332 | 13.8 | 0.633 | 0.0174 |
| 1x4_s3 | 4 | 4, 6, 5 | 2135, 9097, 2974 | 18.6 | 1.27 | 0.0189 |
| 1x4_s3 | 5 | 6, 7, 5 | 30000+, 30000+, 21056 | 22.1 | 20.8 | 0.0405 |
| 4x2_s2 | 2 | 5, 5, 4 | 195, 183, 166 | 9.39 | 0.0956 | 0.0092 |
| 4x2_s2 | 3 | 6, 5, 5 | 3020, 2044, 1755 | 15.3 | 1.2 | 0.0211 |
| 4x2_s2 | 4 | 4, 6, 6 | 3762, 25602, 26090 | 21 | 16.2 | 0.021 |
| 4x2_s2 | 5 | 7, 6, 8 | 30000+, 30000+, 30000+ | 25.4 | 11 | 0.129 |

"Branching" is the mean number of *distinct* child configurations per state.
It grows roughly linearly in the atom count, so the reachable state space
grows like `(|V| choose n) · n!` and BFS hits its 30,000-state cap at five
atoms. SAT stays under 0.2 s throughout. At this size the explicit space is
the obstacle, not the logic.

### 5.2 How the optimal plans use the rectangle

From optimal plans on ten seeds each (a one-off run with a 30 s limit per call):

| arch | atoms | cap | mean `T*` | movers / shot | shots moving > 1 atom | 2-D rectangles (>1 col and >1 row) | conveyor shots |
|---|---|---|---:|---:|---:|---:|---:|
| `2x2_s4` | 6 | none | 8.2 | 1.78 | 55% | 12% | 0% |
| `2x2_s4` | 6 | 1×1 | 10.2 (4 of 10 solved in 30 s) | 1.00 | 0% | 0% | 0% |
| `4x2_s4` | 8 | none | 9.0 (6 of 10 solved in 30 s) | 2.30 | 70% | 50% | 0% |

Optimal plans use the parallelism heavily: on the 2-D spec half of all shots
are genuine rectangles. Conveyor chains never appear, because the hypercube
buses are endpoint-disjoint (no bus destination is a source of the same bus).
On these specs D2 reduces to "no driven lane lands on any atom".

### 5.3 Constraints: AOD capacity and blocked sites

`gate_4x2_s4_hypercube` (source grids up to 8 columns × 4 rows), 6 atoms:

| capacity | blocked | solved | LB | T* | SAT calls | clauses at T* | total (s) | max (s) |
|---|---|---|---|---|---|---|---|---|
| 1x1 | 0 | 1/5 | 4 | 11 | 9 | 27,445 | 116 | 136 |
| 1x1 | 4 | 1/5 | 4 | 13 | 11 | 27,529 | 126 | 135 |
| 1x1 | 8 | 1/5 | 4 | 12 | 11 | 23,032 | 112 | 138 |
| 2x1 | 0 | 5/5 | 4 | 11 | 8 | 24,781 | 22.3 | 68.4 |
| 2x1 | 4 | 5/5 | 4 | 11 | 9 | 21,152 | 17.7 | 56.7 |
| 2x1 | 8 | 4/5 | 4 | 11.5 | 9 | 19,006 | 18.6 | 109 |
| 2x2 | 0 | 5/5 | 4 | 9 | 7 | 18,751 | 15.5 | 22.8 |
| 2x2 | 4 | 5/5 | 4 | 9 | 7 | 16,015 | 3.39 | 15.7 |
| 2x2 | 8 | 5/5 | 4 | 10 | 7 | 15,087 | 1.94 | 70.4 |
| 4x2 | 0 | 5/5 | 4 | 9 | 7 | 18,450 | 5 | 21.6 |
| 4x2 | 4 | 5/5 | 4 | 9 | 7 | 15,739 | 2.24 | 13.3 |
| 4x2 | 8 | 4/5 | 4 | 10 | 7 | 14,690 | 1.69 | 75 |
| none | 0 | 5/5 | 4 | 9 | 6 | 17,083 | 4.25 | 17.7 |
| none | 4 | 5/5 | 4 | 9 | 7 | 14,386 | 2.03 | 14.6 |
| none | 8 | 4/5 | 4 | 10 | 7 | 13,516 | 1.46 | 77.8 |

Medians over all five seeds. `T*` and "SAT calls" are over the solved ones.
"total (s)" includes timeouts at their budget.

* **The tone cap is what makes this hard.** A 4×2 cap changes nothing, since
  optimal shots rarely need more. At 2×1, `T*` rises by two and the median
  solve time by about 5×. At 1×1, `T*` rises further and only one instance
  per row finishes within 180 s. A tighter cap leaves *fewer* shots per step,
  but the plan gets longer and the refutation at `T* − 1` gets much harder.
  This matches §4: the capped problem is the one with a hardness proof.
* **Blocked sites make it easier.** They delete locations (smaller domains,
  fewer clauses) and lengthen the median plan by at most one shot. Eight
  obstacles on 32 sites cut the median time by 2–8×, with one slow outlier
  per setting.

### 5.4 Density: where the exact method stops

| arch | atoms | solved | T* | T*−LB | clauses at T* | refute T*−1 (s) | solve T* (s) | total (s) | max total (s) |
|---|---|---|---|---|---|---|---|---|---|
| 2x2_s4 | 1 | 5/5 | 2 | 0 | 148 | – | 0.00272 | 0.00272 | 0.00527 |
| 2x2_s4 | 2 | 5/5 | 4 | 2 | 1,419 | 0.00411 | 0.00621 | 0.0119 | 0.0134 |
| 2x2_s4 | 3 | 5/5 | 5 | 3 | 2,523 | 0.0067 | 0.00794 | 0.0211 | 0.0367 |
| 2x2_s4 | 4 | 5/5 | 6 | 3 | 3,852 | 0.0119 | 0.00848 | 0.0306 | 0.0349 |
| 2x2_s4 | 5 | 5/5 | 6 | 4 | 4,349 | 0.0129 | 0.00954 | 0.0328 | 0.319 |
| 2x2_s4 | 6 | 5/5 | 8 | 5 | 7,304 | 0.207 | 0.15 | 0.418 | 4.35 |
| 2x2_s4 | 7 | 5/5 | 9 | 6 | 9,454 | 0.614 | 0.533 | 1.34 | 8.25 |
| 2x2_s4 | 8 | 4/5 | 11 | 7.5 | 13,427 | 15.1 | 24.5 | 62.7 | 97.1 |
| 2x2_s4 | 9 | 3/5 | 11 | 7 | 14,585 | 14.6 | 20.3 | 75.3 | 127 |
| 2x2_s4 | 10 | 2/5 | 11 | 8 | 17,529 | 35.1 | 26.8 | 106 | 128 |
| 2x2_s4 | 11 | 0/5 | – | – | 18,822 | 42.4 | – | 120 | 128 |
| 2x2_s4 | 12 | 0/5 | – | – | 20,085 | 23.3 | – | 92.4 | 134 |
| 4x2_s4 | 1 | 5/5 | 2 | 0 | 185 | – | 0.00276 | 0.00276 | 0.00339 |
| 4x2_s4 | 2 | 5/5 | 4 | 2 | 1,818 | 0.00327 | 0.00542 | 0.0114 | 0.0115 |
| 4x2_s4 | 3 | 5/5 | 6 | 3 | 5,862 | 0.0357 | 0.0202 | 0.0755 | 0.151 |
| 4x2_s4 | 4 | 5/5 | 7 | 3 | 9,277 | 0.192 | 0.0317 | 0.283 | 0.605 |
| 4x2_s4 | 5 | 5/5 | 8 | 5 | 12,841 | 0.437 | 0.0722 | 0.946 | 4.51 |
| 4x2_s4 | 6 | 5/5 | 9 | 5 | 17,083 | 3.03 | 0.445 | 3.99 | 19.1 |
| 4x2_s4 | 7 | 5/5 | 10 | 6 | 21,894 | 12.6 | 15.6 | 27.8 | 47.1 |
| 4x2_s4 | 8 | 2/5 | 8.5 | 5 | 23,888 | 8.8 | 1.64 | 70 | 79.5 |
| 4x2_s4 | 9 | 0/5 | – | – | 25,948 | 12 | – | 74.7 | 116 |
| 4x2_s4 | 10 | 2/5 | 10 | 5.5 | 27,868 | 13.2 | 30 | 69.8 | 92.5 |
| 4x2_s4 | 11 | 0/5 | – | – | 29,821 | 10.8 | – | 73.1 | 118 |
| 4x2_s4 | 12 | 0/5 | – | – | 31,758 | 11.1 | – | 73 | 121 |
| 4x2_s4 | 13 | 0/5 | – | – | 38,755 | 38.5 | – | 104 | 131 |
| 4x2_s4 | 14 | 0/5 | – | – | 35,597 | 10.9 | – | 73 | 100 |
| 4x2_s4 | 15 | 0/5 | – | – | 43,208 | 31.7 | – | 96.4 | 124 |
| 4x2_s4 | 16 | 0/5 | – | – | 45,432 | 21.6 | – | 87.6 | 91.2 |

"refute T*−1" is the last unsatisfiable call and "solve T*" the satisfiable
one. Medians are over the solved instances for `T*`, `T*−LB` and those two
columns, and over all instances for clauses and totals, with timeouts
counted at their budget.

* **The formula grows linearly; the effort does not.** Clauses grow about
  linearly in the atom count (148 → 45 k), as §3 predicts. Solve time goes
  from milliseconds to minutes over the same range.
* **The wall is at about 7–8 atoms on both specs.** On the 16-site spec,
  7 atoms (44% fill) solve in about a second and 8 atoms (50%) take about a
  minute. Nothing solves within budget from 11 atoms on. On the 32-site spec,
  7 atoms (22% fill) take about 30 s and from 8 atoms on it mostly times out.
  At that point the formula has only 10–25 k clauses and `T* ≈ 10` on both.
  So what limits the method is plan length together with atom count, not
  fill fraction or formula size.
* **Effort grows geometrically in the horizon.** Within one instance,
  conflicts grow about 4× per extra shot as `T` approaches `T*`. For example,
  one 7-atom instance on `4x2_s4` takes 142, 318, 1.2 k, 8.7 k, 37 k, 161 k
  conflicts for `T = 4..9` (all unsatisfiable), then 226 k at `T* = 10`. Over
  the 28 solved instances that needed more than a second, refutations take a
  median 52% of the time (range 17–97%). So the last two horizons dominate,
  whichever way they come out.
* **`T* − LB` grows with density.** The distance bound is exact for one atom
  and falls behind by 5–8 shots near the wall: congestion, not distance,
  sets the plan length there. This is the regime in which explicit search
  needs a good heuristic and SAT needs many refutations.

### 5.5 Architecture size, and how far the heuristics are from optimal

Quarter fill (`n = |V| / 4`) on every architecture, with the existing search
strategies run on the same instances (`TargetSolver`, default options,
20,000 expansions):

| arch | \|V\| | \|Λ\| | K | atoms | solved | T* | clauses at T* | total (s) | entropy = T* (mean excess) | A* = T* | IDS = T* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1x4_s3 | 12 | 48 | 10 | 3 | 5/5 | 5 | 2,292 | 0.0205 | 5/5 (+0) | 5/5 (+0) | 5/5 (+0) |
| 2x2_s4 | 16 | 64 | 8 | 4 | 5/5 | 6 | 3,852 | 0.0331 | 2/5 (+0.6) | 5/5 (+0) | 3/5 (+0.4) |
| 4x2_s2 | 16 | 64 | 8 | 4 | 5/5 | 6 | 3,831 | 0.0339 | 5/5 (+0) | 5/5 (+0) | 3/5 (+0.4) |
| 1x4_s5 | 20 | 120 | 24 | 5 | 5/5 | 7 | 10,352 | 0.858 | 3/5 (+0.8) | 3/5 (+0.6) | 2/5 (+1.4) |
| gemini_logical | 20 | 110 | 38 | 5 | 5/5 | 6 | 8,214 | 0.114 | 3/5 (+0.4) | 5/5 (+0) | 1/5 (+1) |
| 1x4_s7 | 28 | 224 | 46 | 7 | 4/5 | 9 | 29,729 | 23.2 | 2/4 (+0.5) | 2/4 (+0.5) | 0/4 (+1) |
| 4x2_s4 | 32 | 160 | 10 | 8 | 2/5 | 8.5 | 23,888 | 69.9 | 0/2 (+2) | 0/2 (+1) | 0/2 (+2.5) |
| 1x2_s16 | 32 | 160 | 10 | 8 | 5/5 | 10 | 24,365 | 7.25 | 2/5 (+1.4) | 5/5 (+0) | 2/5 (+3.2) |
| 1x4_s10 | 40 | 440 | 94 | 10 | 0/5 | – | 66,938 | 86.2 | – | – | – |
| 1x8_s10 | 80 | 960 | 96 | 20 | 0/5 | – | 194,416 | 79.5 | – | – | – |
| 4x2_s16 | 128 | 1024 | 22 | 32 | 0/5 | – | 291,606 | 103 | – | – | – |
| gemini_physical | 160 | 1300 | 52 | 40 | 0/5 | – | 503,351 | 87.6 | – | – | – |

The last three columns count instances where the strategy's plan has exactly
`T*` shots, out of those SAT solved, with the mean excess in shots. Medians of
plan length and time per strategy:

| arch | LB | `T*` | entropy shots | A\* shots | IDS shots | entropy (s) | A\* (s) | IDS (s) | SAT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x4_s3` | 3 | 5 | 5 | 5 | 5 | 0.0003 | 0.0001 | 0.0001 | 0.021 |
| `2x2_s4` | 3 | 6 | 7 | 6 | 6 | 0.0003 | 0.0004 | 0.0001 | 0.033 |
| `4x2_s2` | 3 | 6 | 6 | 6 | 6 | 0.0004 | 0.0004 | 0.0001 | 0.034 |
| `1x4_s5` | 2 | 7 | 8 | 8 | 9 | 0.0005 | 0.0014 | 0.0001 | 0.86 |
| `gemini_logical` | 2 | 6 | 7 | 6 | 7 | 0.0004 | 0.0024 | 0.0002 | 0.11 |
| `1x4_s7` | 3 | 9 | 9 | 9 | 10 | 0.0007 | 0.0059 | 0.0002 | 23 |
| `4x2_s4` | 4 | 8.5 | 12 | 10 | 14 | 0.0011 | 0.41 | 0.0008 | 70 |
| `1x2_s16` | 4 | 10 | 11 | 10 | 13 | 0.0011 | 0.14 | 0.0005 | 7.2 |
| `1x4_s10` | 3 | – | 14 | 12 | 14 | 0.0032 | 0.27 | 0.0007 | 86 |
| `1x8_s10` | 4 | – | 25 | – | 27 | 0.023 | 2.8 | 0.0036 | 79 |
| `4x2_s16` | 6 | – | 46 | – | 46 | 0.044 | 9.3 | 0.015 | 103 |
| `gemini_physical` | 5 | – | 74 | – | 92 | 0.057 | 10 | 0.87 | 88 |

(`–` under a strategy: no plan within its expansion budget; under `T*`: SAT
timed out.)

* **Reach.** At quarter fill the exact method proves optima up to about 30
  sites (the `1x4_s7` and `4x2_s4` rows are partly solved). It times out
  everywhere from 40 sites, including on the Gemini specs at the densities
  the compiler sees. Neither formula size (≤ 0.5 M clauses even for Gemini
  physical) nor encoding time is the limit; CDCL search is.
* **The heuristics are near-optimal where it can be checked, but not
  optimal.** A\* (non-exhaustive generator) matches `T*` most often, entropy
  is usually within one shot, and IDS is the weakest. On `4x2_s4`, the spec
  with genuinely 2-D rectangles, every strategy misses by 1–2.5 shots on the
  solved instances. That is the setting where the per-shot choice is a
  biclique problem (§4).
* **On large specs the distance bound is useless.** On Gemini physical at 40
  atoms the bound is 5 and entropy's plan is 74 shots. SAT cannot close a gap
  that wide; telling how good the heuristic plans are there would need a
  much stronger lower bound, not an exact solve.

### 5.6 Ablation: does the encoding matter?

Each pruning and redundancy choice of §2.4 switched off in turn, and two other
solvers, on `2x2_s4` with 6 atoms and `4x2_s4` with 7 atoms (the largest size
the 32-site spec solves reliably):

| arch | variant | solved | vars at T* | clauses at T* | conflicts | conflicts × default (geo mean) | total (s) |
|---|---|---|---|---|---|---|---|
| 2x2_s4 | default | 5/5 | 2,147 | 7,304 | 17,076 | 1 | 0.972 |
| 2x2_s4 | glucose4 | 5/5 | 2,147 | 7,304 | 19,718 | – | 0.739 |
| 2x2_s4 | location_amo | 5/5 | 2,419 | 8,223 | 18,389 | 1.09 | 1.04 |
| 2x2_s4 | minisat22 | 5/5 | 2,147 | 7,304 | 15,811 | – | 0.796 |
| 2x2_s4 | no_distance_pruning | 5/5 | 2,928 | 10,315 | 20,237 | 1.04 | 0.997 |
| 2x2_s4 | no_idle_order | 5/5 | 2,139 | 7,225 | 19,030 | 0.872 | 0.979 |
| 2x2_s4 | no_tight_tones | 5/5 | 2,188 | 7,390 | 23,375 | 1.1 | 1.12 |
| 4x2_s4 | default | 4/5 | 5,659 | 21,894 | 356,240 | 1 | 68.7 |
| 4x2_s4 | glucose4 | 3/5 | 5,659 | 21,894 | 454,962 | – | 87.7 |
| 4x2_s4 | location_amo | 4/5 | 6,569 | 24,712 | 370,977 | 0.971 | 60.2 |
| 4x2_s4 | minisat22 | 3/5 | 4,886 | 18,704 | 80,540 | – | 54.1 |
| 4x2_s4 | no_distance_pruning | 4/5 | 7,986 | 32,137 | 296,976 | 0.793 | 43.1 |
| 4x2_s4 | no_idle_order | 5/5 | 5,649 | 21,775 | 369,872 | 0.864 | 51.2 |
| 4x2_s4 | no_tight_tones | 4/5 | 5,728 | 22,047 | 343,357 | 0.878 | 50.5 |

Conflict counts are deterministic, so the encoding variants are compared on
conflicts, as a geometric mean over the instances both variants solved. They
are not comparable across solvers, so the solver rows are compared on time.
The "solved" counts near the 60 s limit move with machine load: the same
default runs solved 5/5 in §5.4.

* **The encoding details are second-order.** Dropping distance pruning grows
  the formula by up to 47%, and adding the redundant per-location
  at-most-one grows it by 13%. Yet no variant moves the conflict count by
  more than about ±20%, and the direction is not consistent between the two
  specs. CDCL learns what the pruning states. The pruning is still worth
  keeping, because it makes the formula smaller to build and to read.
* **The solver barely matters at this scale.** CaDiCaL, Glucose 4 and
  MiniSat 2.2 land within each other's noise.

This places the difficulty in the problem rather than in the encoding. Any
real improvement has to come from stronger reasoning about it: a better
lower bound than lane distance, symmetry between interchangeable atoms or
shots, or decomposition (for example by zone or by time window). Tuning the
clauses will not get there.

### 5.7 The fixed Gemini spec at low filling

On one fixed spec there are finitely many instances, so NP-hardness is not
defined there. The question for Gemini is practical: how far up in filling can
the exact method go, and how good are the heuristics there? For a growing
Gemini-like family restricted to at most half filling, hardness is open. The
constructions of §4 and §4.1 rely on blocked sites, which are immovable atoms,
so counted as filling they sit far above one half.

Two instance families on the physical spec (160 sites), three seeds each, with
60 s per SAT call and a 120 s budget:

* **CZ staging**, the shape CZ placement hands the router: atoms on home
  sites, paired; in each pair one atom moves to the site next to its partner.
* **random**, as in §5.4.

| kind | atoms | fill | SAT solved | distance bound | `T*` | entropy | A\* | IDS |
|---|---:|---:|---|---|---|---|---|---|
| CZ staging | 4 | 2.5% | 3/3 | 2, 3, 3 | 4, 5, 5 | 4, 5, 5 | 4, 5, 5 | 4, 5, 5 |
| CZ staging | 8 | 5% | 3/3 | 5, 3, 4 | 8, 8, 9 | 9, 8, 10 | 8, 8, 9 | 10, 8, 9 |
| CZ staging | 12 | 7.5% | 0/3 | 5, 3, 4 | – | 14, 10, 12 | –, 10, 11 | 14, 11, 12 |
| CZ staging | 16 | 10% | 0/3 | 5, 4, 4 | – | 16, 14, 15 | – | 19, 14, 17 |
| CZ staging | 32 | 20% | 0/3 | 5, 5, 4 | – | 30, 30, 31 | – | 35, 35, 34 |
| random | 4 | 2.5% | 3/3 | 3, 4, 4 | 7, 9, 9 | 9, 9, 9 | 8, 9, 9 | 9, 11, 9 |
| random | 8 | 5% | 0/3 | 4, 4, 3 | – | 19, 18, 14 | – | 18, 18, 14 |
| random | 32 | 20% | 0/3 | 4, 5, 4 | – | 59, 54, 55 | – | 70, –, 62 |

(`–` for a strategy: no plan within 20,000 expansions.)

* **Exact solving stops at about 5% fill**, far below half filling. Where it
  succeeds, A\* is optimal in 8 of 9 instances and entropy is within 1–2 shots.
* **Plans grow about linearly with the number of moving atoms**, while the
  distance bound stays at 4–5. Congestion cannot explain that at 10–20% fill.

**What fills the gap: bus ordering.** At low fill most of a shot's rectangle
sweeps over empty cells, so what limits sharing is that each shot runs only
*one* bus group, while different atoms need different groups in different
orders. `relaxation.py` keeps only that rule: a plan is a sequence of bus
groups, and each atom must be able to walk to its target using a subsequence of
it. Rectangles, collisions and forced movement are dropped. Every real plan is
such a sequence, so the relaxed optimum `T_bus` is a valid lower bound. It is a
shortest common supersequence over the atoms' route languages.

* Where both are known, `T_bus = T*` in 7 of 8 instances. CZ staging matches
  in all five; on the sixth the relaxation timed out, but its proven bound
  of 9 already equals `T*`. Random gives 7, 8, 9 against 7, 9, 9. So **at low fill, routing on Gemini is
  essentially a bus-scheduling problem**, and spatial packing is nearly free.
* The relaxation is itself hard for generic SAT. It times out from about 12
  atoms, with proven bounds of 9–10 against heuristic plans of 14–59 shots. The
  hard core survives even with congestion removed.

This points to how routing on Gemini can actually be solved: as **bus
scheduling plus per-shot packing**. Choose the order of bus groups, which is a
supersequence problem over at most 52 symbols with short, highly structured
routes, then pack each shot's atoms into rectangles on one bus group's 8 × 5
grid, which is tiny and exact. Generic SAT spends its effort rediscovering that
structure. For CZ staging the routes are a word-bus crossing followed by
site-bit flips, and the flips commute, so the scheduling side is far more
constrained than general shortest common supersequence.

### 5.8 Placement and routing together on Gemini

The CZ-staging stages of §5.7, re-solved with the placement left free (§2.6):
the same starts and pairs, but any slot and either order. `cz_free_half`
pairs half the atoms and leaves the rest as spectators. Three seeds, 60 s per
SAT call, 120 s per stage. Each existing placement strategy routes the same
stage with the entropy search and 20,000 expansions.

| kind | atoms | pairs | SAT solved | LB | `T*` free slot | `T*` fixed slot | LooseGoal | SingleHeuristic | NoHome |
|---|---:|---:|---|---|---|---|---|---|---|
| all paired | 4 | 2 | 3/3 | 2, 2, 3 | 3, 4, 4 | 4, 5, 5 | 4, 5, 5 | 4, 5, 5 | 3, 4, 5 |
| all paired | 8 | 4 | 1/3 | 3, 2, 3 | –, 6, – | 8, 8, 9 | 9, 7, 10 | 9, 8, 10 | 10, 7, 9 |
| all paired | 16 | 8 | 0/3 | 3, 2, 3 | – | – | 15, 13, 14 | 16, 14, 15 | 16, 11, 14 |
| all paired | 32 | 16 | 0/3 | 3, 3, 3 | – | – | 29, 28, 25 | 30, 30, 31 | 32, 27, 27 |
| half paired | 8 | 2 | 3/3 | 2, 2, 3 | 3, 4, 4 | | 4, 5, 5 | 4, 5, 5 | 3, 4, 5 |
| half paired | 12 | 3 | 3/3 | 3, 2, 3 | 6, 4, 6 | | 7, 5, 7 | 7, 6, 7 | 8, 5, 7 |
| half paired | 16 | 4 | 1/3 | 3, 2, 3 | –, 6, – | | 9, 7, 10 | 9, 8, 10 | 10, 7, 9 |
| half paired | 24 | 6 | 1/3 | 3, 2, 3 | –, 6, – | | 14, 10, 12 | 15, 10, 12 | 13, 8, 12 |

* **Choosing the slot is worth shots.** Wherever both are known, the free
  optimum is below the fixed-slot optimum: by one shot at two pairs, and by two
  (8 → 6) on the four-pair stage solved.
* **The placement heuristics are close but not optimal.** On the 15 stages SAT
  solved, NoHome is optimal on 7 (mean excess 0.67 shots, worst +2), LooseGoal
  on 3 (mean +1, worst +4) and SingleHeuristic on 3 (mean +1.2, worst +4). On
  the six-pair stage solved (`T* = 6`), LooseGoal needs 10 and NoHome 8. Every
  heuristic plan passed replay, including the spectator rule.
* **Exact reach is about three to four pairs per stage.** The number of pairs,
  not of spectators, sets the cost. Four pairs solved once in three trials both
  with and without spectators, and three pairs every time. A free goal is
  harder than a fixed one with the same atoms (eight atoms: fixed solved 3/3,
  free 1/3). The goal admits many more end states and the distance bound is
  lower, so there is more to refute.

This sets the size of the segments the exact solver can take. A stage
of up to about three pairs, with any number of spectators, solves optimally on
Gemini in seconds. That is small enough to use the SAT as an exact
sub-solver: for example on batches of pairs within a CZ layer, or to certify
and repair the heuristic's placement for a few pairs at a time.

### 5.9 Short windows cut from heuristic plans

Stitching SAT solves is safe when boundary states are handed over exactly: a
shot's validity depends only on the state it acts on, so any segment
`S_i → S_j` can be replaced by another segment with the same end states.
`window_bench.py` cuts windows of 3, 5 and 8 shots from entropy plans on
Gemini physical, at up to 80 atoms (50% fill), and re-solves each exactly with
both ends fixed. In the *frozen* variant, atoms that do not move in the
original window are blocked sites; otherwise every atom may move.

| window | median time, all movable | median time, frozen | worst | clauses |
|---|---|---|---|---|
| 3 shots | ~0.2 s | ~0.15 s | 0.4 s | 1 k – 35 k |
| 5 shots | 0.5–1 s | 0.3–0.6 s | 1.0 s | 6 k – 150 k |
| 8 shots | 8–33 s | 0.4–15 s | 61 s | 20 k – 470 k |

* **All 108 windows were solved to proven optimality**, at every atom count.
  Cost follows the window length and the number of atoms that move in it, not
  the total atom count. Freezing non-movers cuts the formula 4–20× and the
  time 2–20×; in 1 of 54 windows it missed a one-shot saving that the movable
  variant found.
* **Fixed-boundary windows barely improve the heuristic.** Only 4 of 108
  windows got shorter, each by one shot, all at length 8. Entropy plans are
  already near-optimal locally. The gaps of §5.8 come from global choices: the
  slot each pair uses, and how moves of different pairs interleave across the
  stage. To recover them, windows need freedom at a boundary, such as a free
  pair goal at the CZ moment or unfrozen atoms of a few chosen pairs over a
  longer span.

### 5.10 Greedy layers versus lookahead

`lookahead_bench.py` runs two consecutive CZ layers on atoms that start on
home sites (five seeds per row), and reports total shots over both layers:

* **SAT greedy:** layer 1 optimal, then layer 2 optimal from wherever the
  solver ended layer 1.
* **SAT lex:** layer 1 kept optimal (`first_cz_by` = its optimum), layer 2 as
  cheap as possible.
* **SAT joint:** fewest shots over both layers.
* **NoHome:** placement layer by layer.
* **receding:** `RecedingHorizonCzPlacement` given the next layer as lookahead.

| arch | atoms | pairs per layer | layer-1 optimum | SAT greedy | SAT lex | SAT joint | NoHome | receding |
|---|---:|---:|---|---|---|---|---|---|
| `2x2_s4` | 6 | 2 | 2, 4, 5, 4, 4 | 7, 8, 8, 6, 8 | 5, 7, 7, 6, 7 | 5, 7, 7, 6, 7 | 7, 11, 11, 13, 13 | 7, 7, 9, 8, 10 |
| `2x2_s4` | 6 | 3 | 3, 5, 5, 5, 5 | 8, 11, 10, 5, 8 | 8, 8, 10, 5, 8 | 7, 8, 9, 5, 8 | 11, 17, 17, 14, 14 | 11, 13, 13, 5, 13 |
| `4x2_s4` | 6 | 2 | 3, 3, 4, 5, 5 | 6, 7, 8, 8, 9 | 6, 6, 6, 7, 7 | 6, 6, 6, 7, 7 | 9, 11, 11, 13, 13 | 8, 8, 7, 10, 8 |
| `4x2_s4` | 8 | 3 | 6, 4, 4, 4, 5 | 9, 9, 11, 9, 10 | 7, 9, 8, 7, 7 | 7, –, 8, 7, 7 | 15, 19, 14, 13, 14 | 9, 16, 13, 12, 10 |
| Gemini physical | 6 | 2 | 3, 5, 5, 5, 5 | 6, 9, 7, 8, 10 | 5, 7, 7, 7, 8 | 5, 7, 7, 7, – | 8, 13, 11, 11, 12 | 6, 9, 7, 10, 13 |
| Gemini physical | 8 | 3 | 6, 7, 5, 6, 5 | 12, 12, 12, 12, 9 | –, –, –, –, 8 | – | 14, 21, 15, 17, 13 | 14, 15, 16, 16, 9 |

On the 23 instances where all three SAT totals are known:

* **Greedy layer-by-layer optimisation does cost shots, even when each layer
  is solved exactly.** It is above the joint optimum on 18 of 23, by 1–3
  shots.
* **Almost all of that loss is tie-breaking among equally good layer-1
  plans.** Lexicographic (layer 1 kept optimal) recovers it on 21 of 23. A
  longer layer 1 paid off on only 2, by one shot each. Often several end
  states are equally short for layer 1, and the greedy solve has no reason to
  prefer the one that serves layer 2.
* **Lookahead is what the heuristics most need.** NoHome layer by layer is 2–9
  shots above the joint optimum (mean 5.6). `RecedingHorizonCzPlacement` with
  the next layer cuts that to 0–5 (mean 2.5): it more than halves the gap,
  but leaves about two and a half shots per two layers.
* **The joint formula is harder to solve.** Its horizon spans both layers. On
  Gemini it solves two pairs per layer, not three within 180 s. The
  lexicographic variant is a little cheaper, since `first_cz_by` cuts the CZ
  choices.

For a receding-horizon SAT solver this suggests using the lexicographic form:
solve each layer to its optimum, then choose among its optimal end states
with the next layer as the tie-breaker. It captures nearly all of the
lookahead gain, never makes the current layer worse, and is the cheaper of
the two two-layer solves.

### 5.11 The families in practice

Routing (random starts and targets) at fills of 1/8 and 1/4, and placement
(random starts, all atoms paired) at 1/4, three seeds. Deepening starts at the
bus bound (closed form on H, relaxation SAT on S). The table is the routing
part. A bracket `[a..b]` is the proven lower bound and the entropy plan when
SAT timed out.

| family | grid | atoms (fill) | bus bound | `T*` or `[proven..entropy]` | entropy |
|---|---|---|---|---|---|
| H | 4 × 4 | 4 (25%) | 4, 6, 6 | 4, 6, 6 | 4, 7, 7 |
| H | 4 × 8 | 8 (25%) | 10, 10, 8 | 10, 11, 8 | 13, 13, 9 |
| H | 8 × 8 | 8 (12%) | 10, 11, 8 | 10, 11, 8 | 12, 11, 10 |
| H | 8 × 8 | 16 (25%) | 12, 12, 12 | [12..24], [12..25], [12..26] | 24, 25, 26 |
| H | 8 × 16 | 32 (25%) | 14, 14, 14 | [14..48], [14..42], [14..43] | 48, 42, 43 |
| S | 4 × 6 | 6 (25%) | 6, 7, 6 | 6, 7, 6 | 6, 9, 7 |
| S | 6 × 8 | 6 (12%) | 6, 7, 7 | 6, 7, 7 | 7, 9, 9 |
| S | 6 × 8 | 12 (25%) | 7, 7, 7 | [7..15], [7..12], [7..15] | 15, 12, 15 |
| S | 8 × 8 | 8 (12%) | 6, 7, 6 | 7, [7..12], 6 | 10, 12, 8 |
| S | 8 × 8 | 16 (25%) | 6, 7, 6 | [7..21], [7..18], [7..21] | 21, 18, 21 |

The H 4 × 8 row uses the implied constraint; without it two of the three
timed out at 60 s, and with it they solve in 2.2 s and 22.7 s.

* **Where it can be checked, the bus bound is the answer.** On all 34 routing
  instances SAT solved, `T*` equals the bus bound (32) or exceeds it by one
  (2). At these sizes spatial conflicts rarely cost a shot, and the optimum is
  the `O(log N)` ordering bound.
* **Exact solving stops at about 32–48 sites at 25% fill and 64 at 12%.**
  Past that, SAT times out at the very first horizon, the bus bound itself,
  even with 120 s and the implied constraint on H. Placement solves up to 48
  sites (S 6 × 8, 12 atoms) and times out at 64.
* **The brackets open up on larger grids.** Entropy plans are 0–4 shots above
  `T*` where it is known, but on H 8 × 16 at 25% fill they are 42–48 shots
  against a bound of 14, and on S 8 × 8 at 25%, 18–21 against 6–7. Either
  the optimum stays near the `O(log N)` bound and the heuristic is about 3×
  off, or spatial conflicts start to dominate at larger grids. The exact
  method cannot yet tell these apart.

Settling that needs a strong upper bound at scale, and a lower bound that
sees spatial conflicts. A constructive router that works through the needed
flips (H) or binary shifts (S) one bus group at a time, packing each group's
movers into rectangles, would give the first. Counting, for each needed
group, the rectangles its movers require would give the second.

### 5.12 Constructive routers for H and S

`constructive.py` has two polynomial-time routers. Both rely on every atom's
moves on these families commuting: bit flips on H, power-of-two shifts on S.

* **Sweep** (`route`). It cycles through the bus groups, packs each group's
  movers into greedy maximal rectangles, and lets an atom be swept along when
  its repair comes later in the same sweep. It breaks deadlocks by moving a
  blocker to a free site.
* **Schedule-driven** (`route_scheduled`). It follows a fixed schedule of
  bus groups: the needed flips (H), or every power-of-two shift with both
  signs (S). For each atom it precomputes where the target is still
  reachable, then at each step moves the atoms that must take it and lets
  others ride when that is harmless.

Both are fast (under a second at 16 × 16 with 64 atoms), and every plan
passes replay. Neither is near optimal. On the instances where SAT proved
the optimum they sit 0–5 shots above it, as entropy does. On larger grids
the sweep is worse than entropy (8 × 16 hypercube, 32 atoms: 58–63 shots
against entropy's 42–48), and the schedule-driven router is worse still.

**The difficulty for heuristics is packing, not scheduling.** Given the
*optimal* bus schedule (from the relaxation solve), the schedule-driven
router reaches the optimum on only 14 of 32 small instances, sometimes far
off (19 shots against `T* = 7`). With the right order of bus groups, what
remains is choosing which optional atoms ride and how to cut each step's
rectangles so that later steps stay unobstructed. That is a look-ahead
problem, and greedy packing gets it wrong. It is also the part the
quasi-polynomial argument of §4.2 does not cover.

So neither router can yet tell whether `T*` stays near the `O(log N)` bound
on large grids. A fixed-schedule SAT is the obvious next tool: take the
relaxation's schedule (computable in quasi-polynomial time on S) and let SAT
choose only the rectangles. That removes the bus choice that made the full
formula hard, and leaves exactly the packing problem identified here.

---

## 6. Validation

* **Soundness.** Every plan the SAT solver returns is replayed through
  `AtomStateData.validate_moves` with phantom atoms on blocked sites, plus the
  B1–B3 checks (`replay.py`). The states the formula claims are compared with
  the replayed ones, shot by shot.
* **Exactness.** `oracle.py` runs a BFS whose successor relation is decided by
  the Rust validator: every column × row product of every group, kept iff
  `check_lanes` and `validate_moves` accept it. On 528 random instances (11
  architectures; capacity none, 2×1 and 1×1; blocked sites; atoms without
  targets; infeasible instances) the SAT optimum equals the BFS optimum every
  time. The test suite keeps a seeded subset of these.
* **The rectangle claim** (§1.1) is checked by power set on every group of up
  to 12 lanes.
* **Heuristic plans.** Plans from the entropy, A\* and IDS strategies are also
  replayed and compared with `T*` (§5).

---

## 7. Extensions this formulation admits

* **CZ placement goals.** Implemented in §2.6.
* **Weighted duration.** Attach a weight to each `S[k,s]` (or to the longest
  lane in the shot) and minimise with MaxSAT or pseudo-Boolean optimisation
  instead of horizon deepening.
* **Multi-group shots.** If S3 were relaxed for zone buses (see
  `vacating_lane` in `ops/aod_grid.rs`), (6) becomes "at most one group per
  AOD", and the rest is unchanged.
* **Incremental solving.** Encode once at a maximal horizon and test "at most
  `T`" by assuming `I[T]`. This trades the distance pruning (which depends on
  `T`) for learned-clause reuse.

---

## 8. Running it

```bash
uv run pytest python/tests/benchmarks/test_sat_routing.py
uv run python -m benchmarks.sat_routing.experiments density --out sat_results
```

```python
from benchmarks.sat_routing.model import RoutingModel, RoutingInstance
from benchmarks.sat_routing.solve import solve_optimal

model = RoutingModel.from_json(arch_json)            # or .from_arch(native_spec)
inst = RoutingInstance.from_addresses(model, initial, target, blocked)
report = solve_optimal(inst, max_horizon=30, time_limit_s=60)
report.optimum, report.plan.lane_addresses(model.lanes)
```

---

## References

* D. Kornhauser, G. Miller, P. Spirakis. *Coordinating pebble motion on
  graphs, the diameter of permutation groups, and applications.* FOCS 1984.
* O. Goldreich. *Finding the shortest move-sequence in the graph-generalized
  15-puzzle is NP-hard.* Manuscript, 1984; reprinted in *Studies in
  Complexity and Cryptography*, LNCS 6650, 2011.
* D. Ratner, M. Warmuth. *The (n²−1)-puzzle and related relocation problems.*
  Journal of Symbolic Computation 10, 1990.
* R. Peeters. *The maximum edge biclique problem is NP-complete.* Discrete
  Applied Mathematics 131, 2003.
* J. Orlin. *Contentment in graph theory: covering graphs with cliques.*
  Indagationes Mathematicae 80, 1977.
* T. Jiang, B. Ravikumar. *Minimal NFA problems are hard.* SIAM Journal on
  Computing 22, 1993.
* P. Chalermsook, S. Heydrich, E. Holm, A. Karrenbauer. *Nearly tight
  approximability results for minimum biclique cover and partition.* ESA 2014.
  The partition claim was later acknowledged to be wrong.
