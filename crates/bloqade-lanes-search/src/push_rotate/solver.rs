//! [`SolveResult`]-producing entry point, so Push and Rotate composes with the
//! rest of the solver surface.
//!
//! Adapts the planner's `(LaneGraph, VertexId)` world to the
//! `(ArchSpec, LocationAddr)` one every other router speaks, and packages the
//! scheduled AOD operations as [`MoveSet`] layers.
//!
//! ## Why this exists as a peer rather than a `Strategy` inside the frontier
//!
//! The frontier drivers all share `pop, expand, push` and differ only in node
//! ordering. Push and Rotate is not a search at all — it has no frontier, no
//! node expansion and no heuristic to guide it, so `nodes_expanded` is
//! reported as `0`. What it shares with the others is the *contract*: take a
//! fixed target, return a `SolveResult`.

use std::collections::{HashMap, HashSet};

use bloqade_lanes_bytecode_core::arch::addr::LocationAddr;

use crate::feasibility::graph::{LaneGraph, VertexId};
use crate::primitives::config::{
    Config, ConfigError, validate_initial_locations, validate_target_assignment,
};
use crate::primitives::graph::MoveSet;
use crate::primitives::lane_index::LaneIndex;
use crate::push_rotate::heuristics::{DefaultHeuristics, PlanHeuristics};
use crate::push_rotate::{PlanError, plan_with, schedule::schedule};
use crate::search::result::{SolveResult, SolveStatus};

/// Default cap on emitted single-atom moves.
///
/// Push and Rotate is rule-based, so this is a runaway guard rather than a
/// search budget — a solvable instance is not expected to approach it.
pub const DEFAULT_MOVE_BUDGET: usize = 500_000;

/// Route `initial` to `target` with Push and Rotate.
///
/// Complete for instances with at least two empty locations in every
/// connected component where an atom must move: within that regime a
/// [`SolveStatus::Unsolvable`] result is a *proof* that no solution exists,
/// unlike the search drivers where it means the frontier drained. Outside
/// the regime (or when the planner gets stuck) the result is
/// [`SolveStatus::BudgetExceeded`], which proves nothing.
///
/// The proof is **relative to `blocked`**: callers that encode spectator
/// atoms as blocked locations (see `block_spectators` in the Python
/// placement strategy) get "no solution that leaves the spectators
/// untouched" — unblocking a spectator may make the instance solvable.
///
/// An atom on a site with no lanes can only stay there. If that is where it is
/// meant to be, it is held in place and the rest of the instance is planned
/// without it. If it is meant to leave, or if any location does not exist in
/// the architecture, the result is a proven [`SolveStatus::Unsolvable`].
///
/// An atom with no target may be moved out of the way, and is put back where it
/// started. That is the planner's choice, not part of the request, so when it
/// finds no plan for such a request, the result is not a proof.
///
/// # Errors
///
/// Returns [`ConfigError`] for a malformed request, rejected before any
/// planning runs: a duplicate qubit ID in `initial`, two qubits placed on
/// one initial location, two qubits sharing a target location, or one
/// qubit assigned two targets.
pub fn solve_push_rotate(
    index: &LaneIndex,
    initial: &[(u32, LocationAddr)],
    target: &[(u32, LocationAddr)],
    blocked: &[LocationAddr],
    budget: usize,
) -> Result<SolveResult, ConfigError> {
    solve_push_rotate_with(index, initial, target, blocked, budget, &DefaultHeuristics)
}

/// As [`solve_push_rotate`], with an explicit heuristic strategy.
pub fn solve_push_rotate_with(
    index: &LaneIndex,
    initial: &[(u32, LocationAddr)],
    target: &[(u32, LocationAddr)],
    blocked: &[LocationAddr],
    budget: usize,
    heuristics: &dyn PlanHeuristics,
) -> Result<SolveResult, ConfigError> {
    let root = Config::new(initial.iter().copied())?;
    // Malformed requests are rejected before planning; see
    // `validate_initial_locations` and `validate_target_assignment`.
    validate_initial_locations(initial.iter().copied())?;
    validate_target_assignment(target)?;
    // No atom can be at a location that does not exist, so no plan can start
    // or end with one there.
    if !index.contains_placement(initial) || !index.contains_placement(target) {
        return Ok(SolveResult::proven_unsolvable(root));
    }

    // Where every atom ends: at its target, or where it started if it has
    // none, since the planner puts an atom it displaced back.
    let goal_config = root.with_moves(target);

    let blocked_set: HashSet<u64> = index
        .existing_locations(blocked.iter().copied())
        .iter()
        .map(|l| l.encode())
        .collect();
    let graph = LaneGraph::build(index, &blocked_set);

    // A site with no lanes has no vertex in the lane graph. An atom there can
    // never move, and no other atom can ever meet it, so one that is meant to
    // stay (or has no target) takes no part in the plan. One that is meant to
    // leave is kept, and ends up in the proof that follows.
    let goal_of: HashMap<u32, LocationAddr> = target.iter().copied().collect();
    let (held, initial): (Vec<_>, Vec<_>) = initial.iter().copied().partition(|&(qubit, loc)| {
        let enc = loc.encode();
        graph.vertex_of(enc).is_none()
            && !blocked_set.contains(&enc)
            && goal_of.get(&qubit).is_none_or(|&goal| goal == loc)
    });
    let held_qubits: HashSet<u32> = held.iter().map(|&(qubit, _)| qubit).collect();
    let target: Vec<(u32, LocationAddr)> = target
        .iter()
        .copied()
        .filter(|(qubit, _)| !held_qubits.contains(qubit))
        .collect();

    // A location off the graph is not a planner failure — it is an instance
    // that cannot be expressed, so report it as unsolvable rather than
    // erroring.
    let Some(initial_v) = to_vertices(&graph, &initial) else {
        // Except an atom starting on a blocked site: that is a legal start
        // (the atom only moves off it), which the lane graph simply has no
        // vertex for. The planner cannot represent it, so it gives up, and
        // giving up proves nothing.
        if initial
            .iter()
            .any(|(_, loc)| blocked_set.contains(&loc.encode()))
        {
            return Ok(SolveResult::unsolved(
                SolveStatus::BudgetExceeded,
                root,
                0,
                0,
            ));
        }
        return Ok(SolveResult::proven_unsolvable(root));
    };
    let Some(target_v) = to_vertices(&graph, &target) else {
        return Ok(SolveResult::proven_unsolvable(root));
    };

    let plan = match plan_with(index, &graph, &initial_v, &target_v, budget, heuristics) {
        Ok(p) => p,
        Err(e) => {
            // Only genuine proofs may surface as `Unsolvable`: the fallback
            // path in the target solver promotes this status over the
            // search's own verdict precisely because it is a proof.
            let status = match e {
                // Not proven when an atom has no target. The planner sends
                // such an atom back to where it started, so its verdict is
                // about that goal, and another resting place for the atom may
                // still work.
                PlanError::Unsolvable { .. }
                    if initial
                        .iter()
                        .any(|(qubit, _)| !goal_of.contains_key(qubit)) =>
                {
                    SolveStatus::BudgetExceeded
                }
                // Proven: subgraph confinement differs between initial and
                // goal, or no path to a target exists at all.
                PlanError::Unsolvable { .. } => SolveStatus::Unsolvable,
                // Proven: no sequence of moves creates an atom that does
                // not exist, so a target for one is unsatisfiable.
                PlanError::UnknownQubit { .. } => SolveStatus::Unsolvable,
                // Not proven. `TooFewEmpty` is outside the completeness
                // regime (the instance may still be solvable), and `Stuck`
                // means the planner lost its footing — neither is evidence
                // that no solution exists, so neither may claim it.
                PlanError::TooFewEmpty { .. }
                | PlanError::Stuck { .. }
                | PlanError::BudgetExceeded { .. } => SolveStatus::BudgetExceeded,
            };
            // `Unsolvable` here is the planner's Theorem 1 verdict, so it
            // carries a proof; `BudgetExceeded` is a give-up and does not.
            return Ok(match status {
                SolveStatus::Unsolvable => SolveResult::proven_unsolvable(root),
                _ => SolveResult::unsolved(status, root, 0, 0),
            });
        }
    };

    let Some(batches) = schedule(index, &graph, &plan.moves) else {
        // A plan exists but could not be packaged into AOD operations —
        // a condenser artifact, not evidence about the instance.
        return Ok(SolveResult::unsolved(
            SolveStatus::BudgetExceeded,
            root,
            0,
            0,
        ));
    };

    let move_layers: Vec<MoveSet> = batches
        .iter()
        .map(|b| MoveSet::new(b.lanes.to_vec()))
        .collect();

    // Same contract as the frontier drivers (see `search::verify`): the
    // packaged plan is replayed through the canonical execution model before
    // it leaves the router, so a condenser that batched two atoms into one
    // operation illegally fails here instead of downstream. The push-rotate
    // integration test asserted this by hand; it is now the production path.
    crate::search::verify::assert_move_layers_executable(
        &root,
        &move_layers,
        index,
        &blocked_set,
        &goal_config,
    );

    // `nodes_expanded` is 0 by construction: this is not a search. Cost is the
    // operation count, matching `UniformCost` over the emitted layers so the
    // value is comparable with the frontier drivers'.
    let cost = move_layers.len() as f64;
    Ok(SolveResult::solved(goal_config, move_layers, cost, 0, 0))
}

fn to_vertices(graph: &LaneGraph, pairs: &[(u32, LocationAddr)]) -> Option<Vec<(u32, VertexId)>> {
    pairs
        .iter()
        .map(|&(q, loc)| graph.vertex_of(loc.encode()).map(|v| (q, v)))
        .collect()
}
