//! Single fixed-target solve.
//!
//! [`TargetSolver`] is the composition: `Arc<SearchEngine>` (the
//! arch-bound state) + [`MoveSearch`] (the search configuration). Its
//! `solve(initial, target, blocked, max_expansions)` is the single
//! entry point callers should use.
//!
//! The implementation lives in [`solve_with_engine`] so future tuning and
//! observer wiring happens in exactly one place.

use std::collections::HashSet;
use std::sync::Arc;

use bloqade_lanes_bytecode_core::arch::addr::LocationAddr;

use crate::generators::HeuristicGenerator;
use crate::generators::heuristic::DeadlockPolicy;
use crate::goals::AllAtTarget;
use crate::primitives::config::{Config, ConfigError};
use crate::primitives::context::SearchContext;
use crate::primitives::distance::{DistanceTable, HopDistanceHeuristic};
use crate::primitives::inputs::{Inputs, check_inputs};
use crate::push_rotate::{DEFAULT_MOVE_BUDGET, solve_push_rotate};
use crate::search::engine::SearchEngine;
use crate::search::move_search::MoveSearch;
use crate::search::options::{EntropyOptions, SolveOptions, Strategy};
use crate::search::restarts::run_with_components;
use crate::search::result::SolveResult;
use crate::search::result::SolveStatus;

/// Single-target move-synthesis solver.
///
/// Composes an [`Arc<SearchEngine>`] (arch-bound state) with a
/// [`MoveSearch`] (configuration). `solve` accepts an `(initial,
/// target, blocked)` triple and returns a [`SolveResult`].
///
/// Fixed-target routing is this type's job; the loose-goal entangling
/// variants live in the `placement::*CzPlacement` peers. All of them
/// share the same underlying search via [`solve_with_engine`].
pub struct TargetSolver {
    engine: Arc<SearchEngine>,
    search: MoveSearch,
}

impl TargetSolver {
    /// Build a `TargetSolver` from a shared engine and a search config.
    pub fn new(engine: Arc<SearchEngine>, search: MoveSearch) -> Self {
        Self { engine, search }
    }

    /// Borrow the underlying engine.
    pub fn engine(&self) -> &Arc<SearchEngine> {
        &self.engine
    }

    /// Borrow the search configuration.
    pub fn search(&self) -> &MoveSearch {
        &self.search
    }

    /// Solve a single-target move-synthesis problem.
    ///
    /// A nonexistent initial or target location proves [`SolveStatus::Unsolvable`]
    /// without expanding any nodes. An isolated site can still hold a stationary atom.
    ///
    /// # Arguments
    ///
    /// * `initial` — Starting qubit positions: `(qubit_id, location)` pairs.
    /// * `target` — Desired qubit positions: `(qubit_id, location)` pairs.
    /// * `blocked` — Locations occupied by external atoms (immovable obstacles).
    ///   One that does not exist blocks nothing.
    /// * `max_expansions` — Optional limit on node expansions.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] for duplicate qubit IDs or locations within
    /// `initial` or `target`, even if a location does not exist.
    pub fn solve(
        &self,
        initial: impl IntoIterator<Item = (u32, LocationAddr)>,
        target: impl IntoIterator<Item = (u32, LocationAddr)>,
        blocked: impl IntoIterator<Item = LocationAddr>,
        max_expansions: Option<u32>,
    ) -> Result<SolveResult, ConfigError> {
        solve_with_engine(
            &self.engine,
            &self.search.options,
            Some(&self.search.entropy_options),
            initial,
            target,
            blocked,
            max_expansions,
        )
    }
}

/// Whether swapping `initial` and `target` would change the instance's
/// meaning with respect to `blocked`.
///
/// A `blocked` location is an external atom, so no move may *land* on one —
/// but nothing forbids the root placement from sitting on one, and the
/// generators never check it. That makes an endpoint that overlaps `blocked`
/// asymmetric: as a target it is unreachable, as a root it is merely a
/// starting point the atoms move off. Mirroring across such an endpoint would
/// "solve" an instance that is genuinely unsolvable (target on a blocked
/// location) by producing a plan that parks an atom on top of an external one.
/// The replay verifier now holds blocked sites as immovable phantom atoms, so
/// such a plan would fail at packaging as a generator bug — but it is not one,
/// it is an unsolvable request, and the right verdict is the forward search's
/// own. Skip the mirror instead.
fn mirroring_breaks_blocked(
    blocked: &[LocationAddr],
    initial_pairs: &[(u32, LocationAddr)],
    target_pairs: &[(u32, LocationAddr)],
) -> bool {
    if blocked.is_empty() {
        return false;
    }
    let blocked_set: HashSet<u64> = blocked.iter().map(|l| l.encode()).collect();
    initial_pairs
        .iter()
        .chain(target_pairs)
        .any(|(_, loc)| blocked_set.contains(&loc.encode()))
}

/// Shared implementation backing [`TargetSolver::solve`].
///
/// Builds the distance table, heuristic, goal predicate, search
/// context, and generator factory from the supplied arch (`engine`)
/// and options, then dispatches to
/// [`run_with_components`](crate::search::restarts::run_with_components).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_with_engine(
    engine: &SearchEngine,
    opts: &SolveOptions,
    entropy_opts: Option<&EntropyOptions>,
    initial: impl IntoIterator<Item = (u32, LocationAddr)>,
    target: impl IntoIterator<Item = (u32, LocationAddr)>,
    blocked: impl IntoIterator<Item = LocationAddr>,
    max_expansions: Option<u32>,
) -> Result<SolveResult, ConfigError> {
    solve_with_engine_impl(
        engine,
        opts,
        entropy_opts,
        initial,
        target,
        blocked,
        max_expansions,
        FallbackStart::BestPartial,
    )
}

/// Where the Push and Rotate fallback starts when the search fails.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FallbackStart {
    /// From the search's best partial, when it got anywhere; see
    /// [`finish_with_push_rotate`].
    BestPartial,
    /// From the caller's `initial`. The mirrored solve behind
    /// `backwards_search` uses this, per the refactor plan (critique F2).
    Initial,
}

#[allow(clippy::too_many_arguments)]
fn solve_with_engine_impl(
    engine: &SearchEngine,
    opts: &SolveOptions,
    entropy_opts: Option<&EntropyOptions>,
    initial: impl IntoIterator<Item = (u32, LocationAddr)>,
    target: impl IntoIterator<Item = (u32, LocationAddr)>,
    blocked: impl IntoIterator<Item = LocationAddr>,
    max_expansions: Option<u32>,
    fallback_start: FallbackStart,
) -> Result<SolveResult, ConfigError> {
    // Ahead of every strategy, the Push and Rotate branch, and any feasibility
    // pass: a malformed request is an error, not a verdict.
    let Inputs {
        root,
        target: target_pairs,
        blocked: blocked_locs,
        locations_exist,
    } = check_inputs(engine.index(), initial, target, blocked)?;
    if !locations_exist {
        return Ok(SolveResult::proven_unsolvable(root));
    }
    let blocked_encoded: HashSet<u64> = blocked_locs.iter().map(|l| l.encode()).collect();
    let initial_pairs: Vec<(u32, LocationAddr)> = root.iter().collect();

    // Mirroring: solve `target -> initial` and turn the plan around.
    //
    // Only well-defined when the target is a total assignment over the
    // initial placement's qubits: a mirrored instance needs a single
    // concrete configuration to start from. A partial target
    // has no configuration to start the mirrored solve from, so the option
    // no-ops there rather than mirroring something else.
    //
    // The test below is cardinality only, which is weaker than that: with
    // `check_inputs` already past, an equal-length target can
    // still name a *different* qubit-id set than `root` (root `{0, 1}`,
    // target `{0, 2}`), and such a target is admitted here. Harmless rather
    // than wrong, because `AllAtTarget::is_goal` requires each target qubit
    // to be present in the config: the mirror's goal names a qubit its root
    // does not contain, so the mirror reports `Unsolvable` and that verdict
    // is returned — the same verdict the forward solve reaches, for the
    // mirror-image reason. So the loose check costs a futile search on
    // malformed input, never a wrong plan.
    if opts.backwards_search
        && target_pairs.len() == root.len()
        && !mirroring_breaks_blocked(&blocked_locs, &initial_pairs, &target_pairs)
    {
        // `backwards_search: false` is the recursion guard: the mirrored solve must
        // run forward or this recurses forever.
        let mirrored_opts = SolveOptions {
            backwards_search: false,
            ..opts.clone()
        };
        let mirrored = solve_with_engine_impl(
            engine,
            &mirrored_opts,
            entropy_opts,
            target_pairs.iter().copied(),
            initial_pairs.iter().copied(),
            blocked_locs.iter().copied(),
            max_expansions,
            FallbackStart::Initial,
        )?;
        if mirrored.status != SolveStatus::Solved {
            // An unsolved result reports the configuration the *caller's*
            // solve started from, not the mirror's. The mirror's partial is
            // a suffix of the reversed problem, not a prefix from `root`, so
            // it cannot be resumed from and is dropped.
            return Ok(SolveResult {
                goal_config: root,
                best_partial: None,
                ..mirrored
            });
        }

        // The mirrored plan `[m1, …, mk]` runs `target -> initial`: applying
        // `m1` to the target configuration yields `c1`, and `mk` yields
        // `initial`. Undoing it from `initial` therefore applies `mk` first,
        // backwards — so the plan for `initial -> target` is
        // `[mk⁻¹, m(k-1)⁻¹, …, m1⁻¹]`: the list reversed *and* every element
        // inverted. Doing only one of the two yields a plan that is often
        // still executable but lands somewhere else entirely.
        let layers: Vec<_> = mirrored
            .move_layers
            .iter()
            .rev()
            .map(|layer| layer.inverse())
            .collect();
        // `Config::new` cannot fail: `check_inputs` already rejected duplicate
        // qubit ids.
        let goal_config = Config::new(target_pairs.iter().copied())?;
        // For lane-endpoint and occupancy semantics this is the check that
        // distinguishes a correct transform from a plausible-looking wrong
        // one — it is what rejects reversing without inverting (or the
        // converse), which yields a plan that still executes but lands
        // elsewhere. Runs in release, like every other packaging-time replay
        // in this crate.
        //
        // AOD geometry is direction-blind by construction, so inversion
        // cannot change it: `check_lane_group_geometry` requires a complete
        // grid at both forward ends of the group — the lanes' raw
        // `(zone_id, word_id, site_id)` (the forward sources) and their
        // forward destinations via `lane_endpoints` — so a lane group and its
        // inverse always get the same verdict. (`ArchSpec::validate`, which
        // `SearchEngine` runs on construction, requires every bus to be
        // separable and order-preserving, so the source grid already implies
        // the destination grid; the destination check is a backstop.)
        //
        // Note this is the *second* replay a mirrored plan goes through: the
        // mirror's own plan was already verified inside `run_with_components`
        // (see `extract` in `search/restarts.rs`).
        crate::search::verify::assert_move_layers_executable(
            &root,
            &layers,
            engine.index(),
            &blocked_encoded,
            &goal_config,
        );
        // `nodes_expanded`, `deadlocks` and `cost` describe the search that
        // actually ran; inversion preserves the layer count that `cost`
        // measures, so they carry over unchanged.
        return Ok(SolveResult {
            move_layers: layers,
            goal_config,
            ..mirrored
        });
    }

    // Push and Rotate is not a search, so it bypasses the whole
    // frontier/generator apparatus below rather than being a `Frontier`.
    //
    // `max_expansions` is deliberately NOT mapped onto the planner's move
    // budget: it caps search *node expansions*, a knob for frontier
    // strategies, while the planner is rule-based and needs no exploration
    // budget — its `DEFAULT_MOVE_BUDGET` is a runaway guard, not a search
    // budget. Mapping the (often small) expansion cap onto emitted moves
    // would strangle exactly the solves this strategy exists to finish.
    if opts.strategy == Strategy::PushRotate {
        return solve_push_rotate(
            engine.index(),
            &initial_pairs,
            &target_pairs,
            &blocked_locs,
            DEFAULT_MOVE_BUDGET,
        );
    }

    // Build goal predicate.
    let target_encoded: Vec<(u32, u64)> =
        target_pairs.iter().map(|&(q, l)| (q, l.encode())).collect();

    // Build distance table and heuristic (shared across restarts).
    let target_locs: Vec<u64> = target_encoded.iter().map(|&(_, l)| l).collect();
    let w_t = entropy_opts.map_or(EntropyOptions::default().w_t, |e| e.w_t);
    let dist_table = if w_t > 0.0 {
        DistanceTable::new(&target_locs, engine.index()).with_time_distances(engine.index())
    } else {
        DistanceTable::new(&target_locs, engine.index())
    };
    let heuristic = HopDistanceHeuristic::new(target_pairs.iter().copied(), &dist_table);
    let h_max = |config: &Config| -> f64 { heuristic.estimate_max(config) };
    let h_sum = |config: &Config| -> f64 { heuristic.estimate_sum(config) };

    let goal_obj = AllAtTarget::new(&target_encoded);
    let ctx = SearchContext {
        index: engine.index(),
        dist_table: &dist_table,
        blocked: &blocked_encoded,
        targets: &target_encoded,
        cz_pairs: None,
    };

    let lookahead = opts.lookahead;
    let top_c = opts.top_c;
    let make_generator = |seed: u64, policy: DeadlockPolicy| {
        HeuristicGenerator::configured(seed, policy, lookahead, top_c)
    };

    // The engine's cross-solve blended-column cache: entropy strategies
    // build their heuristic tables from it inside `run_with_components`, so
    // repeated solves against recurring target locations (one solve per
    // candidate layout per CZ layer) skip the distance-column fill entirely.
    let result = run_with_components(
        root.clone(),
        &goal_obj,
        make_generator,
        h_max,
        h_sum,
        &ctx,
        max_expansions,
        opts,
        entropy_opts,
        Some(engine.blended_cache()),
    );

    // Opt-in reliability net. Push and Rotate is complete, so this converts
    // "the search gave up" into either a schedule or a proof that none
    // exists. Only the *failure* path pays for it.
    if opts.fallback_push_rotate && result.status != SolveStatus::Solved {
        return finish_with_push_rotate(
            engine,
            &root,
            &initial_pairs,
            &target_pairs,
            &blocked_locs,
            &blocked_encoded,
            result,
            fallback_start,
        );
    }
    Ok(result)
}

/// The search failed: finish with Push and Rotate.
///
/// With [`FallbackStart::BestPartial`] and a best partial past the root, Push
/// and Rotate runs from the partial's configuration, and a solve returns the
/// chained plan — the search's prefix, then Push and Rotate's layers —
/// replayed from `root`. Otherwise, or when the resumed run fails, it runs
/// from `initial` as before. That second run is also the proof policy (the
/// plan's decision 1): a resumed `Unsolvable` is a claim about the partial
/// configuration, not about the caller's instance, so only a run from
/// `initial` may report a proof.
///
/// Whatever is returned keeps the search's counters, trace and bound
/// statistics: Push and Rotate is not a search and expands nothing, so its
/// own zeros would erase the work the search did.
///
/// The planner batches shots without consulting the architecture's AOD
/// capacity, but a search strategy's plan must fit it, so a planner plan with
/// a shot over the cap is not used (see [`LaneIndex::admits_shot`]).
///
/// [`LaneIndex::admits_shot`]: crate::primitives::lane_index::LaneIndex::admits_shot
#[allow(clippy::too_many_arguments)]
fn finish_with_push_rotate(
    engine: &SearchEngine,
    root: &Config,
    initial_pairs: &[(u32, LocationAddr)],
    target_pairs: &[(u32, LocationAddr)],
    blocked_locs: &[LocationAddr],
    blocked_encoded: &HashSet<u64>,
    search: SolveResult,
    fallback_start: FallbackStart,
) -> Result<SolveResult, ConfigError> {
    let keep_search_counters = |mut finished: SolveResult, search: SolveResult| {
        finished.nodes_expanded = search.nodes_expanded;
        finished.nodes_generated = search.nodes_generated;
        finished.deadlocks = search.deadlocks;
        finished.entropy_trace = search.entropy_trace;
        finished.bound_stats = search.bound_stats;
        finished
    };
    let fits_capacity = |plan: &SolveResult| {
        plan.move_layers
            .iter()
            .all(|layer| engine.index().admits_shot(&layer.decode()))
    };

    let partial = match (fallback_start, &search.best_partial) {
        (FallbackStart::BestPartial, Some(partial)) if !partial.layers.is_empty() => {
            Some(partial.clone())
        }
        _ => None,
    };
    if let Some(partial) = partial {
        let from: Vec<(u32, LocationAddr)> = partial.config.iter().collect();
        let resumed = solve_push_rotate(
            engine.index(),
            &from,
            target_pairs,
            blocked_locs,
            DEFAULT_MOVE_BUDGET,
        )?;
        if resumed.status == SolveStatus::Solved && fits_capacity(&resumed) {
            let mut layers = partial.layers;
            layers.extend(resumed.move_layers);
            crate::search::verify::assert_move_layers_executable(
                root,
                &layers,
                engine.index(),
                blocked_encoded,
                &resumed.goal_config,
            );
            // Every layer is one shot under the objective the search and the
            // planner both report, so the chained cost is the layer count.
            let chained = SolveResult::solved(
                resumed.goal_config,
                layers.clone(),
                layers.len() as f64,
                0,
                0,
            );
            return Ok(keep_search_counters(chained, search));
        }
    }

    let fallback = solve_push_rotate(
        engine.index(),
        initial_pairs,
        target_pairs,
        blocked_locs,
        DEFAULT_MOVE_BUDGET,
    )?;
    if fallback.status == SolveStatus::Solved && fits_capacity(&fallback) {
        return Ok(keep_search_counters(fallback, search));
    }
    // Both failed. Prefer the planner's verdict when it is a *proof* of
    // unsolvability; the search's `Unsolvable` only means its frontier
    // drained, which says nothing. Selecting on `proven` rather than on the
    // status names the property this promotion actually depends on, so a
    // planner path that ever reports `Unsolvable` without a proof stops being
    // promoted instead of silently borrowing the proof's authority.
    if fallback.proven() {
        return Ok(keep_search_counters(fallback, search));
    }
    Ok(search)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::result::Termination;
    use crate::primitives::context::AodCapacity;
    use crate::search::move_search::MoveSearch;
    use crate::search::options::{BoundKind, EntropyOptions};
    use crate::search::result::SolveStatus;
    use crate::test_utils::{aliases_of_every_site, chain_arch_json, example_arch_json, loc};
    use std::sync::Arc;

    fn make_engine() -> Arc<SearchEngine> {
        Arc::new(SearchEngine::from_json(example_arch_json()).unwrap())
    }

    #[test]
    fn solve_checks_stationary_atoms_even_when_another_atom_moves() {
        // Site 2 exists but has no lanes. Site 5 is outside the word.
        let spec = include_str!("../../../../examples/arch/simple.json");
        let engine = SearchEngine::from_json_validated(spec).unwrap();
        let solver = TargetSolver::new(Arc::new(engine), MoveSearch::astar(1.0));
        let route = |site| {
            solver
                .solve(
                    [(0, loc(0, 0)), (1, loc(0, site))],
                    [(0, loc(0, 3)), (1, loc(0, site))],
                    [],
                    Some(100),
                )
                .unwrap()
        };

        let valid = route(2);
        assert_eq!(valid.status, SolveStatus::Solved);
        assert_eq!(valid.move_layers.len(), 1);
        assert_eq!(valid.goal_config.location_of(1), Some(loc(0, 2)));

        let invalid = route(5);
        assert_eq!(invalid.status, SolveStatus::Unsolvable);
        assert!(invalid.proven());
        assert!(invalid.move_layers.is_empty());
        assert_eq!(invalid.nodes_expanded, 0);
    }

    #[test]
    fn solve_checks_both_endpoints_before_search() {
        let solver = TargetSolver::new(make_engine(), MoveSearch::astar(1.0));
        let start = loc(0, 0);
        let end = loc(0, 5);
        for invalid in [
            loc(2, 0),
            loc(0, 10),
            // These out-of-range fields would alias site 0 after address packing.
            LocationAddr {
                zone_id: 256,
                ..start
            },
            loc(65536, 0),
            loc(0, 65536),
        ] {
            for (from, to) in [(invalid, end), (end, invalid), (invalid, invalid)] {
                let result = solver.solve([(0, from)], [(0, to)], [], Some(100)).unwrap();
                assert_eq!(result.status, SolveStatus::Unsolvable);
                assert!(result.proven());
                assert!(result.move_layers.is_empty());
                assert_eq!(result.nodes_expanded, 0);
            }
        }
    }

    /// An out-of-range `blocked` site blocks nothing, not even the real site it
    /// would alias once packed.
    #[test]
    fn a_nonexistent_blocked_site_blocks_nothing() {
        let aliases = aliases_of_every_site(2, 10);
        for strategy in [Strategy::AStar, Strategy::PushRotate] {
            let search = MoveSearch::new(
                SolveOptions {
                    strategy,
                    ..SolveOptions::default()
                },
                Default::default(),
            );
            let result = TargetSolver::new(make_engine(), search)
                .solve([(0, loc(0, 0))], [(0, loc(0, 5))], aliases.clone(), None)
                .unwrap();
            assert_eq!(result.status, SolveStatus::Solved, "{strategy:?}");
        }
    }

    #[test]
    fn nonexistent_sites_do_not_mask_duplicate_placements() {
        let solver = TargetSolver::new(make_engine(), MoveSearch::astar(1.0));
        let valid = [(0, loc(0, 0)), (1, loc(0, 1))];
        let duplicate = [(0, loc(0, 10)), (1, loc(0, 10))];
        assert!(matches!(
            solver.solve(duplicate, valid, [], None),
            Err(ConfigError::DuplicateOccupancy { .. })
        ));
        assert!(matches!(
            solver.solve(valid, duplicate, [], None),
            Err(ConfigError::DuplicateTargetLocation { .. })
        ));
    }

    /// The conveyor-chain fixture (`0→1→2→3→4` along one row). Its bus
    /// destinations overlap its sources, so plans there are genuinely
    /// direction-dependent — unlike the example arch, where each site column
    /// is an isolated 4-node path and every plan is forced.
    fn make_chain_engine() -> Arc<SearchEngine> {
        Arc::new(SearchEngine::from_json(&chain_arch_json()).unwrap())
    }

    /// `SolveResult::proven` carries the root certificate out to the caller.
    ///
    /// One atom, one hop: `h(root)` is 1 and the plan costs 1, so the bound has
    /// proven the plan optimal over *every* legal plan and the driver stops on
    /// that. Turning `bound_terminates` off makes the driver decline to act on
    /// the same certificate, so `proven` goes false while the plan stays the
    /// same -- which is what makes this a test of the reporting rather than of
    /// the search.
    ///
    /// Asserted here, at the `SolveResult` boundary, because the mapping from
    /// `Termination::Exhausted { proof: true }` to this flag happens in
    /// `restarts.rs` and is not observable from the driver's own `SearchResult`.
    #[test]
    fn solve_reports_the_root_certificate_as_proven() {
        let engine = make_engine();
        let solve = |bound_terminates: bool| {
            let search = MoveSearch::entropy().with_entropy_options(EntropyOptions {
                completion_bound: Some(BoundKind::WeightedDistance),
                bound_terminates,
                ..Default::default()
            });
            TargetSolver::new(Arc::clone(&engine), search)
                .solve(
                    [(0, loc(0, 0))],
                    [(0, loc(0, 5))],
                    std::iter::empty(),
                    Some(1000),
                )
                .expect("valid config")
        };

        let stopped = solve(true);
        assert_eq!(stopped.status, SolveStatus::Solved);
        assert!(stopped.proven(), "a plan at h(root) is proven optimal");
        assert_eq!(
            stopped.termination,
            Termination::Exhausted { proof: true },
            "proven must agree with the termination it is derived from"
        );

        let spun = solve(false);
        assert!(
            !spun.proven(),
            "declining to act on the certificate proves nothing"
        );
        assert_eq!(spun.cost.to_bits(), stopped.cost.to_bits());
    }

    /// The spec's `aod_capacity` reaches the shot generator through the
    /// public entry point.
    ///
    /// Three atoms in one row of the example arch move together in a single
    /// 3-lane shot when the capacity is unlimited. Capping the AOD at one
    /// column by one row must serialise that into three 1-lane shots. The
    /// assertion is on the emitted *widths* rather than the layer count, so it
    /// pins the capacity rather than any particular plan length.
    ///
    /// This covers the wiring, not the generator: the capacity has to reach
    /// every shot assembler from the architecture spec, through the engine's
    /// `LaneIndex`.
    #[test]
    fn solve_honours_the_aod_capacity_from_the_arch_spec() {
        let initial: Vec<(u32, LocationAddr)> = (0..3).map(|i| (i, loc(0, i))).collect();
        let target: Vec<(u32, LocationAddr)> = (0..3).map(|i| (i, loc(0, i + 5))).collect();

        let widths = |capacity: Option<AodCapacity>| -> Vec<usize> {
            let spec: bloqade_lanes_bytecode_core::arch::ArchSpec =
                serde_json::from_str(example_arch_json()).unwrap();
            let engine =
                Arc::new(SearchEngine::from_arch_spec(&spec.with_aod_capacity(capacity)).unwrap());
            let search = MoveSearch::default();
            let result = TargetSolver::new(engine, search)
                .solve(
                    initial.clone(),
                    target.clone(),
                    std::iter::empty(),
                    Some(2000),
                )
                .expect("valid config");
            assert_eq!(result.status, SolveStatus::Solved);
            result
                .move_layers
                .iter()
                .map(|m| m.decode().len())
                .collect()
        };

        assert_eq!(
            widths(None),
            vec![3],
            "unlimited capacity should move the row in one shot"
        );
        assert_eq!(
            widths(AodCapacity::new(1, 1)),
            vec![1, 1, 1],
            "a 1x1 AOD cannot carry more than one atom per shot"
        );
    }

    /// A search strategy's Push-and-Rotate fallback never returns a shot over
    /// the architecture's AOD capacity. With no budget the search gives up at
    /// once and the planner batches the row into wider shots: used when
    /// nothing caps them, discarded under a 1x1 cap.
    #[test]
    fn the_push_rotate_fallback_honours_the_aod_capacity() {
        let initial: Vec<(u32, LocationAddr)> = (0..3).map(|i| (i, loc(0, i))).collect();
        let target: Vec<(u32, LocationAddr)> = (0..3).map(|i| (i, loc(0, i + 5))).collect();
        let solve = |capacity: Option<AodCapacity>| {
            let spec: bloqade_lanes_bytecode_core::arch::ArchSpec =
                serde_json::from_str(example_arch_json()).unwrap();
            let engine = SearchEngine::from_arch_spec(&spec.with_aod_capacity(capacity)).unwrap();
            solve_with_engine(
                &engine,
                &SolveOptions {
                    fallback_push_rotate: true,
                    ..SolveOptions::default()
                },
                None,
                initial.clone(),
                target.clone(),
                std::iter::empty(),
                Some(0),
            )
            .unwrap()
        };

        let uncapped = solve(None);
        assert_eq!(uncapped.status, SolveStatus::Solved);
        assert!(
            uncapped.move_layers.iter().any(|m| m.decode().len() > 1),
            "the planner should batch the row"
        );

        let capped = solve(AodCapacity::new(1, 1));
        assert_ne!(capped.status, SolveStatus::Solved);
        assert!(capped.move_layers.is_empty());
    }

    /// Atoms 0 and 1 are one site-bus hop from their targets; atom 2 also
    /// needs a word-bus hop. One expansion is enough to reach a node with
    /// two atoms home but not the goal.
    type Placement = Vec<(u32, LocationAddr)>;

    fn two_of_three_in_one_hop() -> (Placement, Placement) {
        (
            vec![(0, loc(0, 0)), (1, loc(0, 1)), (2, loc(0, 2))],
            vec![(0, loc(0, 5)), (1, loc(0, 6)), (2, loc(1, 7))],
        )
    }

    fn unresolved(config: &Config, target: &[(u32, LocationAddr)]) -> u32 {
        target
            .iter()
            .filter(|&&(q, t)| config.location_of(q) != Some(t))
            .count() as u32
    }

    /// A failed point-goal solve reports how far it got, and the reported
    /// prefix replays from the caller's root to exactly the reported
    /// configuration, which is what a resume needs.
    #[test]
    fn a_failed_solve_reports_a_replayable_best_partial() {
        let engine = make_engine();
        let (initial, target) = two_of_three_in_one_hop();
        let result = TargetSolver::new(Arc::clone(&engine), MoveSearch::astar(1.0))
            .solve(initial.clone(), target.clone(), std::iter::empty(), Some(1))
            .expect("valid config");
        assert_ne!(result.status, SolveStatus::Solved);
        assert!(
            result.nodes_generated > 1,
            "the root's children were generated"
        );

        let partial = result
            .best_partial
            .expect("a failed point-goal solve has a partial");
        assert_eq!(partial.unresolved, unresolved(&partial.config, &target));
        let root = Config::new(initial).unwrap();
        assert!(
            partial.unresolved < unresolved(&root, &target),
            "the search got closer than the root"
        );
        let replayed = crate::search::verify::replay_move_layers(
            &root,
            &partial.layers,
            engine.index(),
            &HashSet::new(),
        )
        .expect("the prefix executes");
        let reached: std::collections::HashMap<u32, LocationAddr> = partial.config.iter().collect();
        assert_eq!(replayed, reached);
    }

    /// A solved result has no partial, and neither does a failed mirrored
    /// solve: the mirror's partial is a suffix of the reversed problem, not a
    /// prefix from the caller's root.
    #[test]
    fn best_partial_is_absent_when_solved_or_mirrored() {
        let engine = make_engine();
        let (initial, target) = two_of_three_in_one_hop();
        let solved = TargetSolver::new(Arc::clone(&engine), MoveSearch::astar(1.0))
            .solve(initial.clone(), target.clone(), std::iter::empty(), None)
            .expect("valid config");
        assert_eq!(solved.status, SolveStatus::Solved);
        assert!(solved.best_partial.is_none());
        assert!(solved.nodes_generated >= solved.nodes_expanded);

        let mirrored = MoveSearch::astar(1.0).with_options(SolveOptions {
            backwards_search: true,
            ..Default::default()
        });
        let failed = TargetSolver::new(engine, mirrored)
            .solve(initial, target, std::iter::empty(), Some(1))
            .expect("valid config");
        assert_ne!(failed.status, SolveStatus::Solved);
        assert!(failed.best_partial.is_none());
    }

    /// The cascade bound gate keeps the refinement's answer and never adds
    /// nodes: every child it drops is one the ungated refinement would have
    /// inserted, and none of them can lead to a strictly cheaper plan.
    #[test]
    fn cascade_bound_gate_keeps_the_plan_and_never_grows_the_graph() {
        use crate::search::options::{InnerStrategy, Strategy};
        let engine = make_engine();
        let initial: Vec<(u32, LocationAddr)> = (0..3).map(|i| (i, loc(0, i))).collect();
        let target: Vec<(u32, LocationAddr)> = (0..3).map(|i| (i, loc(1, i + 5))).collect();
        let solve = |cascade_bound: bool| {
            let search = MoveSearch::default().with_options(SolveOptions {
                strategy: Strategy::Cascade {
                    inner: InnerStrategy::Ids,
                },
                cascade_bound,
                ..Default::default()
            });
            TargetSolver::new(Arc::clone(&engine), search)
                .solve(
                    initial.clone(),
                    target.clone(),
                    std::iter::empty(),
                    Some(2000),
                )
                .expect("valid config")
        };
        let (off, on) = (solve(false), solve(true));
        assert_eq!(on.status, SolveStatus::Solved);
        assert_eq!(on.status, off.status);
        assert_eq!(on.cost.to_bits(), off.cost.to_bits());
        assert!(on.nodes_generated <= off.nodes_generated);
        assert!(on.bound_stats.bound_enabled);
        assert!(!off.bound_stats.bound_enabled);
    }

    /// A failed search's fallback resumes Push and Rotate from the best
    /// partial: the returned plan starts with the search's prefix, and keeps
    /// the search's counters.
    #[test]
    fn fallback_resumes_push_rotate_from_the_best_partial() {
        let engine = make_engine();
        let (initial, target) = two_of_three_in_one_hop();
        let solve = |fallback_push_rotate: bool| {
            let search = MoveSearch::astar(1.0).with_options(SolveOptions {
                fallback_push_rotate,
                ..Default::default()
            });
            TargetSolver::new(Arc::clone(&engine), search)
                .solve(initial.clone(), target.clone(), std::iter::empty(), Some(1))
                .expect("valid config")
        };
        let failed = solve(false);
        let partial = failed.best_partial.expect("the search got past the root");
        assert!(!partial.layers.is_empty());

        let finished = solve(true);
        assert_eq!(finished.status, SolveStatus::Solved);
        assert_eq!(
            finished.move_layers[..partial.layers.len()],
            partial.layers[..],
            "the plan starts with the search's prefix"
        );
        assert_eq!(finished.nodes_expanded, failed.nodes_expanded);
        assert_eq!(finished.nodes_generated, failed.nodes_generated);
        assert_eq!(finished.cost, finished.move_layers.len() as f64);
    }

    /// Decision 1: a resumed run's verdict is about the partial, not the
    /// instance, so when it cannot finish, Push and Rotate reruns from
    /// `initial` and only that run is reported. The partial here parks an atom
    /// on a blocked site, where Push and Rotate cannot start.
    #[test]
    fn a_failed_resume_reruns_push_rotate_from_initial() {
        use crate::search::result::PartialPlan;
        let engine = make_engine();
        let initial = vec![(0u32, loc(0, 0))];
        let target = vec![(0u32, loc(1, 5))];
        let blocked = vec![loc(0, 9)];
        let root = Config::new(initial.clone()).unwrap();
        let blocked_encoded: HashSet<u64> = blocked.iter().map(|l| l.encode()).collect();

        let mut search = SolveResult::unsolved(SolveStatus::BudgetExceeded, root.clone(), 7, 2);
        search.nodes_generated = 11;
        search.best_partial = Some(PartialPlan {
            config: Config::new([(0u32, loc(0, 9))]).unwrap(),
            layers: vec![crate::primitives::graph::MoveSet::from_encoded(vec![])],
            unresolved: 1,
        });

        let finished = finish_with_push_rotate(
            &engine,
            &root,
            &initial,
            &target,
            &blocked,
            &blocked_encoded,
            search,
            FallbackStart::BestPartial,
        )
        .expect("valid request");
        let from_initial = solve_push_rotate(
            engine.index(),
            &initial,
            &target,
            &blocked,
            DEFAULT_MOVE_BUDGET,
        )
        .unwrap();

        assert_eq!(finished.status, SolveStatus::Solved);
        assert_eq!(finished.move_layers, from_initial.move_layers);
        assert_eq!((finished.nodes_expanded, finished.nodes_generated), (7, 11));
    }

    #[test]
    fn target_solver_solves_simple_move() {
        let engine = make_engine();
        let search = MoveSearch::astar(1.0);
        let solver = TargetSolver::new(engine, search);

        let result = solver
            .solve(
                [(0, loc(0, 0))],
                [(0, loc(0, 5))],
                std::iter::empty(),
                Some(1000),
            )
            .unwrap();

        assert_eq!(result.status, SolveStatus::Solved);
        assert!(!result.move_layers.is_empty());
        assert_eq!(result.goal_config.location_of(0), Some(loc(0, 5)));
    }

    /// End-to-end deadlock witness for issue #910: a packed conveyor block whose
    /// only free site is at the head of the chain.
    ///
    /// Atoms fill sites 0-3 of the `0→1→2→3→4` row, site 4 is the lone hole, and
    /// only `q0` is targeted — one site forward, into `q1`. The three atoms
    /// ahead of it are untargeted spectators, so scoring never nominates them
    /// and they never joined the mover set.
    ///
    /// That made the instance a dead end. Under grid-complete activation a
    /// packed block has no chain-free alternative — firing the bus moves *every*
    /// atom on the fired tones, so any single-mover selection here implies
    /// co-moving its neighbours — and with the spectators absent from the mover
    /// set `q0`'s rectangle was rejected, the root had **zero** successors, and
    /// the search returned `Unsolvable` at any budget. One whole-row shift
    /// solves it.
    ///
    /// Reaching `Solved` also proves the assembled chain is *executable*:
    /// `solve_with_engine` replays every returned plan through
    /// `AtomStateData::validate_moves` + `apply_validated` before handing it
    /// back, so a simultaneous shift the hardware model rejected would panic
    /// here rather than pass.
    #[test]
    fn packed_conveyor_block_is_solvable_not_unsolvable() {
        let initial = [
            (0u32, loc(0, 0)),
            (1, loc(0, 1)),
            (2, loc(0, 2)),
            (3, loc(0, 3)),
        ];
        let target = [(0u32, loc(0, 1))];

        for search in [MoveSearch::astar(1.0), MoveSearch::entropy()] {
            let strategy = search.options.strategy;
            let solver = TargetSolver::new(make_chain_engine(), search);
            let result = solver
                .solve(initial, target, std::iter::empty(), Some(10_000))
                .unwrap();

            assert_eq!(
                result.status,
                SolveStatus::Solved,
                "{strategy:?} reported {:?} on a solvable packed conveyor",
                result.status
            );
            assert_eq!(
                result.goal_config.location_of(0),
                Some(loc(0, 1)),
                "{strategy:?}: q0 did not reach its target"
            );
            // The whole row shifts in a single AOD operation: one layer, four
            // lanes, every spectator pushed one site along.
            assert_eq!(
                result.move_layers.len(),
                1,
                "{strategy:?}: expected one whole-row shift, got {:?}",
                result.move_layers
            );
            for (qid, site) in [(1u32, 2u32), (2, 3), (3, 4)] {
                assert_eq!(
                    result.goal_config.location_of(qid),
                    Some(loc(0, site)),
                    "{strategy:?}: spectator q{qid} did not ride the chain"
                );
            }
        }
    }
    // ── `SolveOptions::backwards_search` ──
    //
    // The transform under test is "reverse the layer list AND invert each
    // layer". Getting exactly one of the two right still produces a plausible
    // plan, so every test here leans on the replay verifier
    // (`assert_move_layers_executable`, called inside `solve_with_engine` on
    // the transformed plan) to reject it — a wrong transform panics rather
    // than returning a quietly-wrong result.

    fn backwards_options(strategy: Strategy) -> SolveOptions {
        SolveOptions {
            strategy,
            backwards_search: true,
            ..SolveOptions::default()
        }
    }

    #[test]
    fn backwards_search_solves_and_lands_on_the_requested_target() {
        let engine = make_engine();
        let result = solve_with_engine(
            &engine,
            &backwards_options(Strategy::AStar),
            None,
            [(0, loc(0, 0)), (1, loc(0, 1))],
            [(0, loc(1, 5)), (1, loc(1, 6))],
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();

        assert_eq!(result.status, SolveStatus::Solved);
        assert_eq!(result.goal_config.location_of(0), Some(loc(1, 5)));
        assert_eq!(result.goal_config.location_of(1), Some(loc(1, 6)));
        assert!(!result.move_layers.is_empty());
    }

    #[test]
    fn backwards_and_forward_agree_on_the_goal_configuration() {
        let engine = make_engine();
        let initial = [(0, loc(0, 0)), (1, loc(0, 1))];
        let target = [(0, loc(1, 5)), (1, loc(1, 6))];

        let forward = solve_with_engine(
            &engine,
            &SolveOptions {
                strategy: Strategy::Entropy,
                ..SolveOptions::default()
            },
            None,
            initial,
            target,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();
        let backwards = solve_with_engine(
            &engine,
            &backwards_options(Strategy::Entropy),
            None,
            initial,
            target,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();

        assert_eq!(forward.status, SolveStatus::Solved);
        assert_eq!(backwards.status, SolveStatus::Solved);
        for qubit in [0, 1] {
            assert_eq!(
                backwards.goal_config.location_of(qubit),
                forward.goal_config.location_of(qubit),
                "both directions must land qubit {qubit} on the same location"
            );
        }
    }

    #[test]
    fn backwards_search_returns_the_transformed_mirror_plan() {
        // The discriminating test: a backwards solve must return exactly the
        // mirrored solve's plan, reversed and inverted. A `backwards_search` flag that
        // was silently ignored would return the forward plan instead, which on
        // this conveyor-chain instance is a different plan.
        let engine = make_chain_engine();
        let initial = [(0, loc(0, 0)), (1, loc(0, 2))];
        let target = [(0, loc(0, 3)), (1, loc(0, 4))];

        let mirrored = solve_with_engine(
            &engine,
            &SolveOptions::default(),
            None,
            target,
            initial,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();
        let backwards = solve_with_engine(
            &engine,
            &backwards_options(Strategy::AStar),
            None,
            initial,
            target,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();

        assert_eq!(mirrored.status, SolveStatus::Solved);
        assert_eq!(backwards.status, SolveStatus::Solved);
        let expected: Vec<_> = mirrored
            .move_layers
            .iter()
            .rev()
            .map(|layer| layer.inverse())
            .collect();
        assert_eq!(backwards.move_layers, expected);
        assert_eq!(backwards.nodes_expanded, mirrored.nodes_expanded);
        assert_eq!(backwards.cost, mirrored.cost);
        assert_eq!(backwards.deadlocks, mirrored.deadlocks);

        // Guard the fixture itself: if the forward plan ever coincides with the
        // transformed mirror plan, the assertion above stops discriminating.
        let forward = solve_with_engine(
            &engine,
            &SolveOptions::default(),
            None,
            initial,
            target,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();
        assert_ne!(
            forward.move_layers, expected,
            "the fixture must be direction-sensitive for this test to mean anything"
        );
    }

    #[test]
    fn backwards_search_no_ops_on_a_partial_target() {
        // Two qubits in the initial placement, one target: the mirrored
        // instance is not well-defined (the "initial" of the mirror would not
        // cover every qubit), so the option must be ignored rather than
        // producing a bogus plan.
        let engine = make_engine();
        let initial = [(0, loc(0, 0)), (1, loc(1, 0))];
        let target = [(0, loc(0, 5))];
        let result = solve_with_engine(
            &engine,
            &backwards_options(Strategy::AStar),
            None,
            initial,
            target,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();
        let plain = solve_with_engine(
            &engine,
            &SolveOptions::default(),
            None,
            initial,
            target,
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();

        assert_eq!(result.status, SolveStatus::Solved);
        assert_eq!(result.goal_config.location_of(0), Some(loc(0, 5)));
        assert_eq!(
            result.move_layers, plain.move_layers,
            "the option must be a no-op, not a different (mirrored) solve"
        );
    }

    #[test]
    fn backwards_search_reports_the_root_placement_when_the_mirror_fails() {
        // Site columns are disjoint on the example arch, so no plan connects
        // column 0 to column 1 in either direction. An unsolved result must
        // report the *original* initial configuration, not the mirror's.
        let engine = make_engine();
        let result = solve_with_engine(
            &engine,
            &backwards_options(Strategy::AStar),
            None,
            [(0, loc(0, 0))],
            [(0, loc(0, 6))],
            std::iter::empty(),
            Some(200),
        )
        .unwrap();

        assert_ne!(result.status, SolveStatus::Solved);
        assert!(result.move_layers.is_empty());
        assert_eq!(result.goal_config.location_of(0), Some(loc(0, 0)));
    }

    #[test]
    fn backwards_search_no_ops_when_an_endpoint_sits_on_a_blocked_location() {
        // The target location holds an external atom, so the instance is
        // unsolvable. The mirror would start *on* that location and happily
        // move away, "solving" it with a plan that parks qubit 0 on top of the
        // blocker — which the replay verifier would now reject as a generator
        // bug (panic) rather than as the unsolvable request it is. The option
        // must decline to mirror here.
        let engine = make_engine();
        let result = solve_with_engine(
            &engine,
            &backwards_options(Strategy::AStar),
            None,
            [(0, loc(0, 0))],
            [(0, loc(0, 5))],
            [loc(0, 5)],
            Some(200),
        )
        .unwrap();

        assert_ne!(
            result.status,
            SolveStatus::Solved,
            "a target on a blocked location has no valid plan"
        );
        assert!(result.move_layers.is_empty());
    }

    #[test]
    fn inverting_and_reversing_a_plan_twice_is_the_identity() {
        // The transform is its own inverse, which is exactly why solving the
        // mirror and applying it yields a plan for the original instance.
        let engine = make_engine();
        let forward = solve_with_engine(
            &engine,
            &SolveOptions::default(),
            None,
            [(0, loc(0, 0)), (1, loc(0, 1))],
            [(0, loc(1, 5)), (1, loc(1, 6))],
            std::iter::empty(),
            Some(2000),
        )
        .unwrap();
        assert_eq!(forward.status, SolveStatus::Solved);
        assert!(forward.move_layers.len() > 1, "need a non-trivial plan");

        let once: Vec<_> = forward
            .move_layers
            .iter()
            .rev()
            .map(|layer| layer.inverse())
            .collect();
        let twice: Vec<_> = once.iter().rev().map(|layer| layer.inverse()).collect();
        assert_eq!(twice, forward.move_layers);
        assert_ne!(
            once, forward.move_layers,
            "a single application must actually change the plan"
        );
    }

    /// An atom may start on a blocked site (it only moves off), but Push and
    /// Rotate's lane graph has no vertex there. Its giving up must not be
    /// promoted to a proof over the search's own verdict: the instance is
    /// solvable, as the unbudgeted search shows.
    #[test]
    fn a_start_on_a_blocked_site_is_not_a_fallback_proof() {
        let engine = make_engine();
        let solve = |strategy: Strategy, fallback_push_rotate: bool, budget: Option<u32>| {
            solve_with_engine(
                &engine,
                &SolveOptions {
                    strategy,
                    fallback_push_rotate,
                    ..SolveOptions::default()
                },
                None,
                [(0, loc(0, 0))],
                [(0, loc(0, 5))],
                [loc(0, 0)],
                budget,
            )
            .unwrap()
        };

        assert_eq!(
            solve(Strategy::AStar, false, None).status,
            SolveStatus::Solved
        );
        for result in [
            solve(Strategy::AStar, true, Some(0)),
            solve(Strategy::PushRotate, false, None),
        ] {
            assert_eq!(result.status, SolveStatus::BudgetExceeded);
            assert!(!result.proven(), "{:?}", result.termination);
        }
    }
}
