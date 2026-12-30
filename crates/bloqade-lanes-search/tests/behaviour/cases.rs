//! The behaviour-net case corpus: plain data against the `spec` types.
//!
//! The corpus is a permanent fixture: add a case whenever a change reaches a
//! path it does not cover yet, and never delete one just because its golden
//! moved.
//!
//! Group prefixes in the case names:
//! - `route/`: fixed-target routing, every strategy on every instance. The
//!   instances span the Gemini specs and seven synthetic topologies (conveyor
//!   chains, a blocked chain head, a zone bus, zones with aligned site buses,
//!   asymmetric lane durations, a word bus with a `site_map`).
//! - `fallback/`, `mirror/`, `bound/`, `edge/`: the routing paths the
//!   benchmark gate covers weakly or not at all.
//! - `knobs/`: solver options no other group sets (AOD capacity, restarts,
//!   weight, seed, goal quota, deadlock policy, lookahead, `top_c`, `w_t`).
//! - `cz/`: CZ stages through each placement, including larger ones and
//!   stages on a non-Gemini arch.
//! - `anticipate/`: current behaviour that planned work is expected to change
//!   on purpose (see `docs/superpowers/plans/2026-08-18-search-refactor-epics.md`).
//!   When that work lands, only these goldens should move.

use crate::spec::{
    Arch, Case, Deadlock, Expect, Knobs, Loc, Mover, Placement, Problem, ProblemSpec, Status,
    Strategy, loc, zloc,
};

/// Expansion budget for routing cases: enough for the small instances here,
/// small enough to keep the debug-build suite fast.
const BUDGET: Option<u32> = Some(300);

type Placed = Vec<(u32, Loc)>;

fn placed(list: &[(u32, Loc)]) -> Placed {
    list.to_vec()
}

struct Instance {
    name: &'static str,
    arch: Arch,
    initial: Placed,
    target: Placed,
}

/// The fixed-target instances every strategy is run on.
fn instances() -> Vec<Instance> {
    vec![
        Instance {
            name: "logical_one_atom",
            arch: Arch::GeminiLogical,
            initial: placed(&[(0, loc(0, 0))]),
            target: placed(&[(0, loc(2, 0))]),
        },
        Instance {
            name: "logical_three_atoms",
            arch: Arch::GeminiLogical,
            initial: placed(&[(0, loc(0, 0)), (1, loc(2, 0)), (2, loc(4, 0))]),
            target: placed(&[(0, loc(1, 0)), (1, loc(3, 0)), (2, loc(5, 0))]),
        },
        Instance {
            name: "physical_two_atoms",
            arch: Arch::GeminiPhysical,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1))]),
            target: placed(&[(0, loc(1, 0)), (1, loc(1, 1))]),
        },
        Instance {
            name: "physical_four_atoms",
            arch: Arch::GeminiPhysical,
            initial: placed(&[
                (0, loc(0, 0)),
                (1, loc(0, 2)),
                (2, loc(2, 1)),
                (3, loc(2, 3)),
            ]),
            target: placed(&[
                (0, loc(1, 1)),
                (1, loc(1, 3)),
                (2, loc(3, 0)),
                (3, loc(3, 2)),
            ]),
        },
        // A cyclic permutation of words: no atom can go straight to its
        // target, so every plan needs a temporary move.
        Instance {
            name: "logical_cycle",
            arch: Arch::GeminiLogical,
            initial: placed(&[(0, loc(0, 0)), (1, loc(2, 0)), (2, loc(4, 0))]),
            target: placed(&[(0, loc(2, 0)), (1, loc(4, 0)), (2, loc(0, 0))]),
        },
        // A cyclic permutation of sites inside an even word, which has no
        // site bus: the atoms have to detour through an odd word.
        Instance {
            name: "physical_site_cycle",
            arch: Arch::GeminiPhysical,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1)), (2, loc(0, 2))]),
            target: placed(&[(0, loc(0, 1)), (1, loc(0, 2)), (2, loc(0, 0))]),
        },
        // Six atoms crossing between two word pairs.
        Instance {
            name: "physical_congested",
            arch: Arch::GeminiPhysical,
            initial: placed(&[
                (0, loc(0, 0)),
                (1, loc(0, 1)),
                (2, loc(0, 2)),
                (3, loc(2, 0)),
                (4, loc(2, 1)),
                (5, loc(2, 2)),
            ]),
            target: placed(&[
                (0, loc(2, 1)),
                (1, loc(2, 2)),
                (2, loc(3, 0)),
                (3, loc(0, 1)),
                (4, loc(0, 2)),
                (5, loc(1, 0)),
            ]),
        },
        // ── Synthetic architectures ──
        // Site bus 0 -> 5, then word bus 0 -> 1 on site 5.
        Instance {
            name: "example_site_then_word",
            arch: Arch::Example,
            initial: placed(&[(0, loc(0, 0))]),
            target: placed(&[(0, loc(1, 5))]),
        },
        // The same two hops for two atoms side by side: each hop is one
        // rectangle carrying both.
        Instance {
            name: "example_pair_in_parallel",
            arch: Arch::Example,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1))]),
            target: placed(&[(0, loc(1, 5)), (1, loc(1, 6))]),
        },
        // One atom along the whole conveyor: four hops.
        Instance {
            name: "chain_single_atom",
            arch: Arch::Chain,
            initial: placed(&[(0, loc(0, 0))]),
            target: placed(&[(0, loc(0, 4))]),
        },
        // A row of four shifts one site along the conveyor. Every
        // destination but the last is vacated in the same shot, so one
        // conveyor operation does it (#896).
        Instance {
            name: "chain_row_shift",
            arch: Arch::Chain,
            initial: placed(&[
                (0, loc(0, 0)),
                (1, loc(0, 1)),
                (2, loc(0, 2)),
                (3, loc(0, 3)),
            ]),
            target: placed(&[
                (0, loc(0, 1)),
                (1, loc(0, 2)),
                (2, loc(0, 3)),
                (3, loc(0, 4)),
            ]),
        },
        // Three atoms fill the chain, so its head (site 2) cannot vacate on
        // the chain bus. The head escapes over the word bus, then the other
        // two shift along the chain: two shots on two different buses (#910).
        Instance {
            name: "chain_blocked_head",
            arch: Arch::ChainWithSiding,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1)), (2, loc(0, 2))]),
            target: placed(&[(0, loc(0, 1)), (1, loc(0, 2)), (2, loc(1, 2))]),
        },
        // Across the zone bus, memory (zone 1) to gate (zone 0): one hop.
        Instance {
            name: "zone_bus_forward",
            arch: Arch::TwoZoneBus,
            initial: placed(&[(0, zloc(1, 1, 0))]),
            target: placed(&[(0, zloc(0, 0, 0))]),
        },
        // And back, on the reverse lane.
        Instance {
            name: "zone_bus_backward",
            arch: Arch::TwoZoneBus,
            initial: placed(&[(0, zloc(0, 0, 0))]),
            target: placed(&[(0, zloc(1, 1, 0))]),
        },
        // One lift in each zone. The buses share an id, but a shot must not
        // mix zones, so this takes two shots.
        Instance {
            name: "two_zone_lift_both",
            arch: Arch::TwoZoneAlignedSiteBus,
            initial: placed(&[(0, zloc(0, 0, 0)), (1, zloc(1, 1, 0))]),
            target: placed(&[(0, zloc(0, 0, 2)), (1, zloc(1, 1, 2))]),
        },
        // Two lifts inside one zone: a single rectangle.
        Instance {
            name: "two_zone_lift_one_zone",
            arch: Arch::TwoZoneAlignedSiteBus,
            initial: placed(&[(0, zloc(0, 0, 0)), (1, zloc(0, 0, 1))]),
            target: placed(&[(0, zloc(0, 0, 2)), (1, zloc(0, 0, 3))]),
        },
        // Out and back over the lane whose reverse takes a different time.
        Instance {
            name: "asymmetric_swap",
            arch: Arch::AsymmetricDuration,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 6))]),
            target: placed(&[(0, loc(1, 5)), (1, loc(0, 1))]),
        },
        // ── The sparse 2D two-zone grid (storage = zone 0, gate = zone 1) ──
        // Storage row 0 site 1 to gate row 0 site 2: one site hop to an edge
        // column, three row hops up it, the zone bus, two site hops: seven.
        Instance {
            name: "zoned_one_atom_up",
            arch: Arch::TwoZoneGrid,
            initial: placed(&[(0, zloc(0, 0, 1))]),
            target: placed(&[(0, zloc(1, 4, 2))]),
        },
        // The same route back down.
        Instance {
            name: "zoned_one_atom_down",
            arch: Arch::TwoZoneGrid,
            initial: placed(&[(0, zloc(1, 4, 2))]),
            target: placed(&[(0, zloc(0, 0, 1))]),
        },
        // Three atoms from storage row 0 to gate row 0, through the one bus.
        Instance {
            name: "zoned_three_up",
            arch: Arch::TwoZoneGrid,
            initial: placed(&[(0, zloc(0, 0, 0)), (1, zloc(0, 0, 1)), (2, zloc(0, 0, 2))]),
            target: placed(&[(0, zloc(1, 4, 0)), (1, zloc(1, 4, 1)), (2, zloc(1, 4, 2))]),
        },
        // Six atoms from storage rows 0-1 to gate rows 0-1.
        Instance {
            name: "zoned_six_up",
            arch: Arch::TwoZoneGrid,
            initial: placed(&[
                (0, zloc(0, 0, 0)),
                (1, zloc(0, 0, 1)),
                (2, zloc(0, 0, 2)),
                (3, zloc(0, 1, 0)),
                (4, zloc(0, 1, 1)),
                (5, zloc(0, 1, 2)),
            ]),
            target: placed(&[
                (0, zloc(1, 4, 0)),
                (1, zloc(1, 4, 1)),
                (2, zloc(1, 4, 2)),
                (3, zloc(1, 5, 0)),
                (4, zloc(1, 5, 1)),
                (5, zloc(1, 5, 2)),
            ]),
        },
        // Three atoms up and three down at once: counterflow through the bus.
        Instance {
            name: "zoned_six_counterflow",
            arch: Arch::TwoZoneGrid,
            initial: placed(&[
                (0, zloc(0, 0, 0)),
                (1, zloc(0, 0, 1)),
                (2, zloc(0, 0, 2)),
                (3, zloc(1, 4, 0)),
                (4, zloc(1, 4, 1)),
                (5, zloc(1, 4, 2)),
            ]),
            target: placed(&[
                (0, zloc(1, 4, 1)),
                (1, zloc(1, 4, 2)),
                (2, zloc(1, 4, 3)),
                (3, zloc(0, 0, 0)),
                (4, zloc(0, 0, 1)),
                (5, zloc(0, 0, 2)),
            ]),
        },
        // ── A word bus with a site map (bottom row of word 0 -> top row of
        // word 1) ──
        // Both atoms ride the mapped bus together: one two-lane shot.
        Instance {
            name: "site_map_two_forward",
            arch: Arch::SiteMappedWordBus,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1))]),
            target: placed(&[(0, loc(1, 2)), (1, loc(1, 3))]),
        },
        // The same shot backward: word 1's top row onto word 0's bottom row.
        Instance {
            name: "site_map_two_backward",
            arch: Arch::SiteMappedWordBus,
            initial: placed(&[(0, loc(1, 2)), (1, loc(1, 3))]),
            target: placed(&[(0, loc(0, 0)), (1, loc(0, 1))]),
        },
        // Word 0's top row cannot board the bus: drop to the bottom row on
        // the site bus first, then ride the map. Two shots.
        Instance {
            name: "site_map_two_via_site_hop",
            arch: Arch::SiteMappedWordBus,
            initial: placed(&[(0, loc(0, 2)), (1, loc(0, 3))]),
            target: placed(&[(0, loc(1, 2)), (1, loc(1, 3))]),
        },
    ]
}

fn route(arch: Arch, strategy: Strategy, initial: Placed, target: Placed) -> ProblemSpec {
    ProblemSpec {
        arch,
        strategy,
        knobs: Knobs::default(),
        problem: Problem::Route {
            initial,
            target,
            blocked: Vec::new(),
        },
        budget: BUDGET,
    }
}

fn case(name: impl Into<String>, spec: ProblemSpec) -> Case {
    Case {
        name: name.into(),
        spec,
        expect: Expect::default(),
    }
}

impl Case {
    fn expect(mut self, expect: Expect) -> Self {
        self.expect = expect;
        self
    }
}

impl ProblemSpec {
    fn knobs(mut self, knobs: Knobs) -> Self {
        self.knobs = knobs;
        self
    }

    fn budget(mut self, budget: Option<u32>) -> Self {
        self.budget = budget;
        self
    }

    fn blocked(mut self, list: &[Loc]) -> Self {
        match &mut self.problem {
            Problem::Route { blocked, .. } | Problem::CzStage { blocked, .. } => {
                *blocked = list.to_vec();
            }
        }
        self
    }
}

pub fn all() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(route_cases());
    cases.extend(fallback_cases());
    cases.extend(mirror_cases());
    cases.extend(bound_cases());
    cases.extend(edge_cases());
    cases.extend(location_cases());
    cases.extend(knob_cases());
    cases.extend(false_unsolvable_cases());
    cases.extend(cz_cases());
    cases.extend(big_cz_cases());
    cases.extend(anticipate_cases());
    cases
}

fn instance(name: &str) -> Instance {
    instances()
        .into_iter()
        .find(|i| i.name == name)
        .expect("instance exists")
}

fn on(instance: &Instance, strategy: Strategy) -> ProblemSpec {
    route(
        instance.arch,
        strategy,
        instance.initial.clone(),
        instance.target.clone(),
    )
}

/// Solver knobs no other group sets, each on an instance where it can matter.
fn knob_cases() -> Vec<Case> {
    let congested = instance("physical_congested");
    let cycle = instance("logical_cycle");
    let two = instance("physical_two_atoms");
    let row = instance("chain_row_shift");
    let asym = instance("asymmetric_swap");
    let cap = |x, y| Knobs {
        aod_capacity: Some((x, y)),
        ..Knobs::default()
    };
    let mut cases = vec![
        // A 1x1 AOD cap allows one atom per shot. The two atoms that shared a
        // shot now need two.
        case(
            "knobs/aod_1x1/physical_two_atoms/astar",
            on(&two, Strategy::AStar).knobs(cap(1, 1)),
        )
        .expect(solved_in(2)),
        // The conveyor shift has to go head first, one atom per shot: four.
        case(
            "knobs/aod_1x1/chain_row_shift/astar",
            on(&row, Strategy::AStar).knobs(cap(1, 1)),
        )
        .expect(solved_in(4)),
        // Push and Rotate does not honour the cap (documented on the option).
        case(
            "knobs/aod_1x1/physical_two_atoms/push_rotate",
            on(&two, Strategy::PushRotate).knobs(cap(1, 1)),
        ),
        case(
            "knobs/aod_2x1/physical_congested/entropy",
            on(&congested, Strategy::Entropy).knobs(cap(2, 1)),
        ),
        case(
            "knobs/aod_2x1/physical_congested/dfs",
            on(&congested, Strategy::Dfs).knobs(cap(2, 1)),
        ),
        // Weighted A*.
        case(
            "knobs/weight_2/physical_congested/astar",
            on(&congested, Strategy::AStar).knobs(Knobs {
                weight: Some(2.0),
                ..Knobs::default()
            }),
        ),
        case(
            "knobs/weight_2/logical_cycle/astar",
            on(&cycle, Strategy::AStar).knobs(Knobs {
                weight: Some(2.0),
                ..Knobs::default()
            }),
        ),
        // Entropy's seeded perturbation, alone and across restarts.
        case(
            "knobs/seed_7/physical_congested/entropy",
            on(&congested, Strategy::Entropy).knobs(Knobs {
                seed: Some(7),
                ..Knobs::default()
            }),
        ),
        case(
            "knobs/seed_7_restarts_3/physical_congested/entropy",
            on(&congested, Strategy::Entropy).knobs(Knobs {
                seed: Some(7),
                restarts: Some(3),
                ..Knobs::default()
            }),
        ),
        // The entropy driver's goal quota.
        case(
            "knobs/goal_candidates_1/logical_cycle/entropy",
            on(&cycle, Strategy::Entropy).knobs(Knobs {
                max_goal_candidates: Some(1),
                ..Knobs::default()
            }),
        ),
        case(
            "knobs/goal_candidates_10/logical_cycle/entropy",
            on(&cycle, Strategy::Entropy).knobs(Knobs {
                max_goal_candidates: Some(10),
                ..Knobs::default()
            }),
        ),
    ];
    // Parallel restarts, reduced by pick_best.
    for strategy in [Strategy::Entropy, Strategy::Ids, Strategy::Dfs] {
        cases.push(case(
            format!("knobs/restarts_4/physical_congested/{}", strategy.label()),
            on(&congested, strategy).knobs(Knobs {
                restarts: Some(4),
                ..Knobs::default()
            }),
        ));
    }
    // The heuristic generator's deadlock policy.
    for (label, policy) in [
        ("skip", Deadlock::Skip),
        ("move_blockers", Deadlock::MoveBlockers),
        ("all_moves", Deadlock::AllMoves),
    ] {
        for strategy in [Strategy::Dfs, Strategy::Greedy] {
            cases.push(case(
                format!(
                    "knobs/deadlock_{label}/physical_congested/{}",
                    strategy.label()
                ),
                on(&congested, strategy).knobs(Knobs {
                    deadlock_policy: Some(policy),
                    ..Knobs::default()
                }),
            ));
        }
    }
    for strategy in [Strategy::AStar, Strategy::Entropy] {
        cases.push(case(
            format!("knobs/lookahead/physical_congested/{}", strategy.label()),
            on(&congested, strategy).knobs(Knobs {
                lookahead: true,
                ..Knobs::default()
            }),
        ));
    }
    for strategy in [Strategy::Greedy, Strategy::Dfs] {
        cases.push(case(
            format!("knobs/top_c_2/physical_congested/{}", strategy.label()),
            on(&congested, strategy).knobs(Knobs {
                top_c: Some(2),
                ..Knobs::default()
            }),
        ));
    }
    // Lane-duration weighting in the entropy heuristic, on the arch where a
    // lane and its reverse take different times, and on a hard instance.
    for (label, w_t) in [("0", 0.0), ("1", 1.0)] {
        for (name, inst) in [
            ("asymmetric_swap", &asym),
            ("physical_congested", &congested),
        ] {
            cases.push(case(
                format!("knobs/w_t_{label}/{name}/entropy"),
                on(inst, Strategy::Entropy).knobs(Knobs {
                    w_t: Some(w_t),
                    ..Knobs::default()
                }),
            ));
        }
    }
    cases
}

/// A known-wrong verdict, pinned so that fixing it shows up as an intended
/// golden change. `zoned_six_up` is solvable (Push and Rotate solves it, and
/// so does entropy), yet the frontier drivers drain their frontier well under
/// budget and report `unsolvable`: their move generator cannot reach every
/// state this sparse topology needs. The verdict is not claimed as a proof,
/// but it is still wrong. These goldens record that; they are not
/// expectations.
fn false_unsolvable_cases() -> Vec<Case> {
    let six = instance("zoned_six_up");
    let mut cases: Vec<Case> = [Strategy::AStar, Strategy::Dfs, Strategy::Ids]
        .into_iter()
        .map(|strategy| {
            case(
                format!("edge/false_unsolvable/zoned_six_up/{}", strategy.label()),
                on(&six, strategy).budget(Some(5000)),
            )
        })
        .collect();
    // The witness that the instance is solvable.
    cases.push(
        case(
            "edge/false_unsolvable/zoned_six_up/push_rotate_witness",
            on(&six, Strategy::PushRotate),
        )
        .expect(Expect {
            status: Some(Status::Solved),
            ..Expect::default()
        }),
    );
    // The cause is the generator's completeness, not the drivers. The
    // heuristic generator only proposes moves toward targets; on a
    // deadlocked configuration the default policy (`Skip`) proposes
    // nothing, so this sparse funnel's deadlocks become dead ends and the
    // frontier drains. `AllMoves` falls back to every legal move there,
    // restoring completeness, and all three drivers then solve it.
    //
    // `AllMoves` is deliberately not the default (decided 2026-09-23): it
    // grows the search graph sharply elsewhere, for example 10x the nodes on
    // the zoned three-pair loose-goal stage, and costs move events on
    // `adder_4`. At the production budget of 300 this instance is
    // budget-exceeded under `Skip`, not drained. So this stays a known
    // limitation, pinned here.
    for strategy in [Strategy::AStar, Strategy::Dfs, Strategy::Ids] {
        cases.push(
            case(
                format!(
                    "edge/false_unsolvable/zoned_six_up/{}_all_moves",
                    strategy.label()
                ),
                on(&six, strategy).budget(Some(5000)).knobs(Knobs {
                    deadlock_policy: Some(Deadlock::AllMoves),
                    ..Knobs::default()
                }),
            )
            .expect(Expect {
                status: Some(Status::Solved),
                ..Expect::default()
            }),
        );
    }
    cases
}

/// A CZ stage with the given atoms and pairs.
fn stage(
    arch: Arch,
    placement: Placement,
    strategy: Strategy,
    initial: &[(u32, Loc)],
    pairs: &[(u32, u32)],
) -> ProblemSpec {
    ProblemSpec {
        arch,
        strategy,
        knobs: Knobs::default(),
        problem: Problem::CzStage {
            placement,
            initial: placed(initial),
            pairs: pairs.to_vec(),
            blocked: Vec::new(),
            future: Vec::new(),
        },
        budget: BUDGET,
    }
}

/// Larger CZ stages, and CZ stages on a non-Gemini arch.
fn big_cz_cases() -> Vec<Case> {
    let placements: [(&str, Placement, Strategy); 4] = [
        (
            "single_heuristic",
            Placement::SingleHeuristic { candidates: None },
            Strategy::AStar,
        ),
        ("loose_goal", Placement::LooseGoal, Strategy::Ids),
        ("nohome", Placement::NoHome, Strategy::Entropy),
        (
            "receding_horizon",
            Placement::RecedingHorizon,
            Strategy::Ids,
        ),
    ];
    // Eight atoms on home words, four pairs.
    let logical_four_pairs: Vec<(u32, Loc)> = (0..8).map(|q| (q, loc(2 * q, 0))).collect();
    // Four pairs over two word pairs and two sites, with two spectators.
    let physical_four_pairs = [
        (0, loc(0, 0)),
        (1, loc(2, 0)),
        (2, loc(0, 1)),
        (3, loc(2, 1)),
        (4, loc(4, 0)),
        (5, loc(6, 0)),
        (6, loc(4, 1)),
        (7, loc(6, 1)),
        (8, loc(0, 2)),
        (9, loc(2, 2)),
    ];
    let four_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)];
    // On the example arch an atom keeps its site index modulo 5, and CZ
    // partners share a site index: sites 0 and 5 can pair, sites 0 and 1
    // never can.
    let example_pairable = [(0, loc(0, 0)), (1, loc(0, 5))];
    let example_unpairable = [(0, loc(0, 0)), (1, loc(0, 1))];
    // Two and three pairs lined up in storage rows 0-1.
    let zoned_two_pairs = [
        (0, zloc(0, 0, 0)),
        (1, zloc(0, 0, 1)),
        (2, zloc(0, 0, 2)),
        (3, zloc(0, 0, 3)),
    ];
    let zoned_three_pairs = [
        (0, zloc(0, 0, 0)),
        (1, zloc(0, 0, 1)),
        (2, zloc(0, 0, 2)),
        (3, zloc(0, 1, 0)),
        (4, zloc(0, 1, 1)),
        (5, zloc(0, 1, 2)),
    ];
    let mut cases = Vec::new();
    for (name, placement, strategy) in placements {
        cases.push(case(
            format!("cz/{name}/logical_four_pairs"),
            stage(
                Arch::GeminiLogical,
                placement.clone(),
                strategy,
                &logical_four_pairs,
                &four_pairs,
            ),
        ));
        cases.push(case(
            format!("cz/{name}/physical_four_pairs_spectators"),
            stage(
                Arch::GeminiPhysical,
                placement.clone(),
                strategy,
                &physical_four_pairs,
                &four_pairs,
            ),
        ));
        cases.push(case(
            format!("cz/{name}/example_pairable"),
            stage(
                Arch::Example,
                placement.clone(),
                strategy,
                &example_pairable,
                &[(0, 1)],
            ),
        ));
        cases.push(case(
            format!("cz/{name}/example_unpairable"),
            stage(
                Arch::Example,
                placement.clone(),
                strategy,
                &example_unpairable,
                &[(0, 1)],
            ),
        ));
        // On the two-zone grid only the gate zone has CZ pairs, so every
        // pair starting in storage has to cross the one zone bus to entangle.
        //
        // NoHome used to report these `solved` in zero layers with every atom
        // still in storage: its per-pair target rule skipped a pair whose
        // location has no CZ partner, so each target defaulted to where the
        // qubit already was. (No starting location here has a partner, so no
        // pair starts paired; only gate words 4-7 do.) #1052 fixed it: such a
        // pair now goes to a free entangling slot, and an unplaceable pair
        // makes the stage unsolvable.
        cases.push(case(
            format!("cz/{name}/zoned_two_pairs_from_storage"),
            stage(
                Arch::TwoZoneGrid,
                placement.clone(),
                strategy,
                &zoned_two_pairs,
                &[(0, 1), (2, 3)],
            ),
        ));
        cases.push(case(
            format!("cz/{name}/zoned_three_pairs_from_storage"),
            stage(
                Arch::TwoZoneGrid,
                placement.clone(),
                strategy,
                &zoned_three_pairs,
                &[(0, 1), (2, 3), (4, 5)],
            ),
        ));
    }
    // NoHome's other mover selections, on the stages where the choice of
    // mover matters (the crate default is covered above).
    for (label, mover) in [("rule", Mover::Rule), ("route_all", Mover::RouteAll)] {
        let knobs = Knobs {
            mover_selection: Some(mover),
            ..Knobs::default()
        };
        for (instance, arch, initial, pairs) in [
            (
                "logical_four_pairs",
                Arch::GeminiLogical,
                &logical_four_pairs[..],
                &four_pairs[..],
            ),
            (
                "physical_four_pairs_spectators",
                Arch::GeminiPhysical,
                &physical_four_pairs[..],
                &four_pairs[..],
            ),
            (
                "example_pairable",
                Arch::Example,
                &example_pairable[..],
                &[(0, 1)][..],
            ),
        ] {
            cases.push(case(
                format!("cz/nohome/{label}/{instance}"),
                stage(arch, Placement::NoHome, Strategy::Entropy, initial, pairs)
                    .knobs(knobs.clone()),
            ));
        }
    }
    // Eight pairs exceed the default sample. Moving the second qubit of
    // every other pair lets all eight use one word shot, then one forward
    // site shot (1 -> 3 and 5 -> 7). No word bus connects these sites directly.
    let mut alternating = Vec::new();
    for word in [0, 4, 8, 12] {
        for site in [1, 3, 7, 5] {
            alternating.push((alternating.len() as u32, loc(word, site)));
        }
    }
    let pairs: Vec<_> = (0..16).step_by(2).map(|q| (q, q + 1)).collect();
    cases.push(
        case(
            "cz/nohome/ranked/shared_bus_outside_sample",
            stage(
                Arch::GeminiPhysical,
                Placement::NoHome,
                Strategy::CascadeIds,
                &alternating,
                &pairs,
            )
            .knobs(Knobs {
                backwards_search: true,
                ..Knobs::default()
            }),
        )
        .expect(solved_in(2)),
    );
    // The rule's candidate routes but Push and Rotate ranks another first.
    // The ranked pick is routed too and wins on fewer layers here...
    cases.push(case(
        "cz/nohome/ranked/logical_ranked_pick_wins",
        stage(
            Arch::GeminiLogical,
            Placement::NoHome,
            Strategy::Entropy,
            &[
                (0, loc(16, 0)),
                (1, loc(10, 0)),
                (2, loc(12, 0)),
                (3, loc(4, 0)),
            ],
            &[(0, 1), (2, 3)],
        ),
    ));
    // ...and here it fails to route, which ends the phase on the rule's plan
    // rather than sending it down the ranked list...
    cases.push(case(
        "cz/nohome/ranked/physical_ranked_pick_fails_after_rule",
        stage(
            Arch::GeminiPhysical,
            Placement::NoHome,
            Strategy::AStar,
            &[
                (0, loc(6, 1)),
                (1, loc(0, 7)),
                (2, loc(0, 3)),
                (3, loc(10, 6)),
                (4, loc(12, 5)),
                (5, loc(14, 0)),
                (6, loc(18, 6)),
            ],
            &[(0, 1), (2, 3), (4, 5)],
        ),
    ));
    // ...and with seven pairs, over `max_mover_candidates`, the winner is one
    // of the seeded samples rather than the rule or a single-pair flip.
    cases.push(case(
        "cz/nohome/ranked/physical_seven_pairs_sampled",
        stage(
            Arch::GeminiPhysical,
            Placement::NoHome,
            Strategy::Entropy,
            &[
                (0, loc(0, 6)),
                (1, loc(8, 3)),
                (2, loc(2, 5)),
                (3, loc(18, 7)),
                (4, loc(8, 4)),
                (5, loc(4, 3)),
                (6, loc(6, 7)),
                (7, loc(8, 2)),
                (8, loc(12, 7)),
                (9, loc(16, 1)),
                (10, loc(10, 0)),
                (11, loc(6, 0)),
                (12, loc(10, 7)),
                (13, loc(12, 6)),
            ],
            &[(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)],
        ),
    ));
    cases
}

fn solved_in(layers: usize) -> Expect {
    Expect {
        status: Some(Status::Solved),
        layers: Some(layers),
        ..Expect::default()
    }
}

/// Hand-verified answers for the instances small enough to check by hand.
fn hand_verified(instance: &str, strategy: Strategy) -> Option<Expect> {
    // Every strategy, Push and Rotate included, must find these.
    let for_all = match instance {
        // Word 0 to word 2 on the logical arch is three word-bus hops.
        "logical_one_atom" => Some(3),
        // Both atoms shift word 0 -> word 1 on their own sites: one AOD shot.
        "physical_two_atoms" => Some(1),
        _ => None,
    };
    if let Some(layers) = for_all {
        return Some(solved_in(layers));
    }
    // Hand-derived optima (see each instance's comment). Only the strategies
    // that are provably optimal here, A* and BFS, must hit them; the others
    // may legitimately do worse.
    let optimum = match instance {
        "example_site_then_word" | "example_pair_in_parallel" => 2,
        "chain_single_atom" => 4,
        "chain_row_shift" => 1,
        "chain_blocked_head" => 2,
        "zone_bus_forward" | "zone_bus_backward" => 1,
        "two_zone_lift_both" => 2,
        "two_zone_lift_one_zone" => 1,
        // Forward and backward site-bus moves need separate shots, then the
        // word-bus hop: three.
        "asymmetric_swap" => 3,
        "zoned_one_atom_up" | "zoned_one_atom_down" => 7,
        // One two-lane shot on the mapped bus; with a site hop first, two.
        "site_map_two_forward" | "site_map_two_backward" => 1,
        "site_map_two_via_site_hop" => 2,
        _ => return None,
    };
    matches!(strategy, Strategy::AStar | Strategy::Bfs).then(|| solved_in(optimum))
}

fn route_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for instance in instances() {
        for strategy in Strategy::ALL {
            let spec = route(
                instance.arch,
                strategy,
                instance.initial.clone(),
                instance.target.clone(),
            );
            let mut c = case(
                format!("route/{}/{}", instance.name, strategy.label()),
                spec,
            );
            if let Some(expect) = hand_verified(instance.name, strategy) {
                c = c.expect(expect);
            }
            cases.push(c);
        }
    }
    cases
}

fn fallback_cases() -> Vec<Case> {
    let six = instances()
        .into_iter()
        .find(|i| i.name == "zoned_six_up")
        .expect("instance exists");
    let on_six = |strategy, backwards_search| {
        route(six.arch, strategy, six.initial.clone(), six.target.clone()).knobs(Knobs {
            fallback_push_rotate: true,
            backwards_search,
            ..Knobs::default()
        })
    };
    let one_atom = || {
        route(
            Arch::GeminiLogical,
            Strategy::AStar,
            placed(&[(0, loc(0, 0))]),
            placed(&[(0, loc(2, 0))]),
        )
        .budget(Some(1))
    };
    vec![
        // Three layers cannot be found in one expansion.
        case("fallback/off_budget_exhausted", one_atom()).expect(Expect {
            status: Some(Status::BudgetExceeded),
            ..Expect::default()
        }),
        // Push and Rotate finishes it, keeping the search's counters. The
        // best partial is the root (one hop resolves nothing), so it restarts.
        case(
            "fallback/on_rescues_exhausted_search",
            one_atom().knobs(Knobs {
                fallback_push_rotate: true,
                ..Knobs::default()
            }),
        )
        .expect(Expect {
            status: Some(Status::Solved),
            layers: Some(3),
            ..Expect::default()
        }),
        // A target on a blocked site: Push and Rotate proves it unsolvable,
        // and that proof is promoted over the search's unproven verdict.
        case(
            "fallback/on_promotes_unsolvable_proof",
            one_atom()
                .budget(BUDGET)
                .blocked(&[loc(2, 0)])
                .knobs(Knobs {
                    fallback_push_rotate: true,
                    ..Knobs::default()
                }),
        )
        .expect(Expect {
            status: Some(Status::Unsolvable),
            proven: Some(true),
            ..Expect::default()
        }),
        // Resume (Epic 2B): these searches stop with most atoms home (the
        // `partial:` lines of `route/zoned_six_up/*`), so Push and Rotate
        // finishes from there and the plan is the search's prefix plus its
        // layers. Compare `route/zoned_six_up/push_rotate`, a run from the
        // initial placement.
        case(
            "fallback/resume/zoned_six_up/dfs",
            on_six(Strategy::Dfs, false),
        )
        .expect(Expect {
            status: Some(Status::Solved),
            ..Expect::default()
        }),
        case(
            "fallback/resume/zoned_six_up/astar",
            on_six(Strategy::AStar, false),
        )
        .expect(Expect {
            status: Some(Status::Solved),
            ..Expect::default()
        }),
        // A mirrored solve never resumes (critique F2): Push and Rotate
        // restarts from the mirrored instance's start.
        case(
            "fallback/resume/mirror_restarts/zoned_six_up/dfs",
            on_six(Strategy::Dfs, true),
        ),
    ]
}

fn mirror_cases() -> Vec<Case> {
    let mirrored = |budget| {
        route(
            Arch::GeminiPhysical,
            Strategy::AStar,
            placed(&[(0, loc(0, 0)), (1, loc(0, 1))]),
            placed(&[(0, loc(1, 0)), (1, loc(1, 1))]),
        )
        .budget(budget)
        .knobs(Knobs {
            backwards_search: true,
            ..Knobs::default()
        })
    };
    vec![
        case("mirror/solves", mirrored(BUDGET)).expect(Expect {
            status: Some(Status::Solved),
            layers: Some(1),
            ..Expect::default()
        }),
        // A failed mirror returns the root, not a partial.
        case("mirror/fails_returns_root", mirrored(Some(1))).expect(Expect {
            status: Some(Status::BudgetExceeded),
            layers: Some(0),
            ..Expect::default()
        }),
    ]
}

fn bound_cases() -> Vec<Case> {
    let bounded = |instance: &Instance, strategy, terminates| {
        route(
            instance.arch,
            strategy,
            instance.initial.clone(),
            instance.target.clone(),
        )
        .knobs(Knobs {
            completion_bound: true,
            bound_terminates: Some(terminates),
            ..Knobs::default()
        })
    };
    let mut cases = Vec::new();
    for instance in instances() {
        // On logical_one_atom the bound at the root is 3, the optimum, so the
        // root certificate proves the plan optimal -- but only when the bound
        // may end the search.
        let certified = instance.name == "logical_one_atom";
        let mut terminates = case(
            format!("bound/{}/entropy", instance.name),
            bounded(&instance, Strategy::Entropy, true),
        );
        let mut spins = case(
            format!("bound/{}/entropy_no_terminate", instance.name),
            bounded(&instance, Strategy::Entropy, false),
        );
        if certified {
            terminates = terminates.expect(Expect {
                status: Some(Status::Solved),
                layers: Some(3),
                proven: Some(true),
                ..Expect::default()
            });
            spins = spins.expect(Expect {
                status: Some(Status::Solved),
                proven: Some(false),
                ..Expect::default()
            });
        }
        cases.push(terminates);
        cases.push(spins);
    }
    cases
}

fn edge_cases() -> Vec<Case> {
    let logical = |initial: &[(u32, Loc)], target: &[(u32, Loc)]| {
        route(
            Arch::GeminiLogical,
            Strategy::AStar,
            placed(initial),
            placed(target),
        )
    };
    vec![
        case(
            "edge/already_at_goal",
            logical(&[(0, loc(0, 0))], &[(0, loc(0, 0))]),
        )
        .expect(Expect {
            status: Some(Status::Solved),
            layers: Some(0),
            ..Expect::default()
        }),
        // The search drains its frontier without proving anything.
        case(
            "edge/blocked_destination",
            logical(&[(0, loc(0, 0))], &[(0, loc(2, 0))]).blocked(&[loc(2, 0)]),
        )
        .expect(Expect {
            status: Some(Status::Unsolvable),
            proven: Some(false),
            ..Expect::default()
        }),
        case(
            "edge/duplicate_target_location",
            logical(
                &[(0, loc(0, 0)), (1, loc(2, 0))],
                &[(0, loc(4, 0)), (1, loc(4, 0))],
            ),
        )
        .expect(Expect {
            error: true,
            ..Expect::default()
        }),
        case(
            "edge/duplicate_initial_qubit",
            logical(&[(0, loc(0, 0)), (0, loc(2, 0))], &[(0, loc(4, 0))]),
        )
        .expect(Expect {
            error: true,
            ..Expect::default()
        }),
        // Partial targets: the corner no benchmark or caller reaches.
        case(
            "edge/partial_target/astar",
            logical(&[(0, loc(0, 0)), (1, loc(2, 0))], &[(0, loc(4, 0))]),
        ),
        // Push and Rotate sends an untargeted atom back to where it started.
        case(
            "edge/partial_target/push_rotate",
            ProblemSpec {
                strategy: Strategy::PushRotate,
                ..logical(&[(0, loc(0, 0)), (1, loc(2, 0))], &[(0, loc(4, 0))])
            },
        ),
        // Atom 0 has to give up its site for good, so the planner's goal for
        // it cannot be met. That is no proof: A* solves this.
        case(
            "edge/partial_target/contested/astar",
            route(
                Arch::IsolatedSites,
                Strategy::AStar,
                placed(&[(0, loc(1, 1)), (1, loc(0, 0))]),
                placed(&[(1, loc(1, 1))]),
            ),
        )
        .expect(Expect {
            status: Some(Status::Solved),
            ..Expect::default()
        }),
        case(
            "edge/partial_target/contested/push_rotate",
            route(
                Arch::IsolatedSites,
                Strategy::PushRotate,
                placed(&[(0, loc(1, 1)), (1, loc(0, 0))]),
                placed(&[(1, loc(1, 1))]),
            ),
        )
        .expect(Expect {
            proven: Some(false),
            ..Expect::default()
        }),
    ]
}

/// Atoms on sites with no lanes, which exist and can hold an atom, and on
/// locations the architecture does not have, which cannot.
fn location_cases() -> Vec<Case> {
    let isolated = loc(0, 2);
    let nonexistent = loc(0, 3);
    let unsolvable = |proven| Expect {
        status: Some(Status::Unsolvable),
        proven: Some(proven),
        ..Expect::default()
    };
    let routed = |strategy, initial: &[(u32, Loc)], target: &[(u32, Loc)]| {
        route(
            Arch::IsolatedSites,
            strategy,
            placed(initial),
            placed(target),
        )
    };
    let stage_beside = |placement, strategy, spectator| ProblemSpec {
        arch: Arch::IsolatedSites,
        strategy,
        knobs: Knobs::default(),
        problem: Problem::CzStage {
            placement,
            initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1)), (2, spectator)]),
            pairs: vec![(0, 1)],
            blocked: Vec::new(),
            future: Vec::new(),
        },
        budget: BUDGET,
    };
    let single = || Placement::SingleHeuristic { candidates: None };

    let mut cases = Vec::new();
    // One hop on the site bus, past an atom that stays on an isolated site.
    for strategy in [Strategy::AStar, Strategy::PushRotate] {
        cases.push(
            case(
                format!("edge/isolated_site/stationary/{}", strategy.label()),
                routed(
                    strategy,
                    &[(0, loc(0, 0)), (1, isolated)],
                    &[(0, loc(0, 1)), (1, isolated)],
                ),
            )
            .expect(solved_in(1)),
        );
    }
    // Two hops on a budget of one expansion, so the fallback finishes it.
    cases.push(
        case(
            "edge/isolated_site/stationary/astar_fallback",
            ProblemSpec {
                budget: Some(1),
                ..routed(
                    Strategy::AStar,
                    &[(0, loc(0, 0)), (1, isolated)],
                    &[(0, loc(1, 1)), (1, isolated)],
                )
            }
            .knobs(Knobs {
                fallback_push_rotate: true,
                ..Knobs::default()
            }),
        )
        .expect(solved_in(2)),
    );
    // No lane leaves an isolated site or reaches one, which is a proof.
    cases.push(
        case(
            "edge/isolated_site/must_leave/push_rotate",
            routed(Strategy::PushRotate, &[(0, isolated)], &[(0, loc(0, 1))]),
        )
        .expect(unsolvable(true)),
    );
    cases.push(
        case(
            "edge/isolated_site/must_enter/push_rotate",
            routed(Strategy::PushRotate, &[(0, loc(0, 0))], &[(0, isolated)]),
        )
        .expect(unsolvable(true)),
    );
    // No strategy can place an atom on a nonexistent site. The endpoint
    // check proves this before either search or the fallback planner runs.
    for (name, strategy, fallback_push_rotate) in [
        ("astar", Strategy::AStar, false),
        ("push_rotate", Strategy::PushRotate, false),
        ("astar_fallback", Strategy::AStar, true),
    ] {
        cases.push(
            case(
                format!("edge/nonexistent_site/target/{name}"),
                routed(strategy, &[(0, loc(0, 0))], &[(0, nonexistent)]).knobs(Knobs {
                    fallback_push_rotate,
                    ..Knobs::default()
                }),
            )
            .expect(unsolvable(true)),
        );
    }
    // CZ stages with a spectator on an isolated site: it is in no one's way.
    // The control reaches the target's partner in two hops.
    for (name, placement, strategy) in [
        ("single_heuristic", single(), Strategy::AStar),
        ("loose_goal", Placement::LooseGoal, Strategy::Ids),
        (
            "receding_horizon",
            Placement::RecedingHorizon,
            Strategy::Ids,
        ),
        ("nohome", Placement::NoHome, Strategy::AStar),
    ] {
        cases.push(
            case(
                format!("edge/isolated_site/spectator/{name}"),
                stage_beside(placement, strategy, isolated),
            )
            .expect(Expect {
                status: Some(Status::Solved),
                ..Expect::default()
            }),
        );
    }
    // The same stage with the spectator on a location that does not exist. No
    // placement can start there. The other placements check that before they
    // search, so it is a proof; the single-heuristic placement finds no valid
    // candidate, which is not.
    for (name, placement, strategy, proven) in [
        ("single_heuristic", single(), Strategy::AStar, false),
        ("loose_goal", Placement::LooseGoal, Strategy::Ids, true),
        (
            "receding_horizon",
            Placement::RecedingHorizon,
            Strategy::Ids,
            true,
        ),
        ("nohome", Placement::NoHome, Strategy::AStar, true),
    ] {
        cases.push(
            case(
                format!("edge/nonexistent_site/spectator/{name}"),
                stage_beside(placement, strategy, nonexistent),
            )
            .expect(unsolvable(proven)),
        );
    }
    // The first candidate sends the pair to the isolated sites, where no lane
    // goes. Routing it would spend the budget that the second one needs.
    cases.push(
        case(
            "edge/isolated_site/unreachable_candidate/single_heuristic",
            ProblemSpec {
                arch: Arch::IsolatedSites,
                strategy: Strategy::AStar,
                knobs: Knobs::default(),
                problem: Problem::CzStage {
                    placement: Placement::SingleHeuristic {
                        candidates: Some(vec![
                            placed(&[(0, isolated), (1, loc(1, 2))]),
                            placed(&[(0, loc(1, 1)), (1, loc(0, 1))]),
                        ]),
                    },
                    initial: placed(&[(0, loc(0, 0)), (1, loc(0, 1))]),
                    pairs: vec![(0, 1)],
                    blocked: Vec::new(),
                    future: Vec::new(),
                },
                budget: Some(3),
            },
        )
        .expect(solved_in(2)),
    );
    cases
}

/// A CZ stage on the logical arch: four atoms on home (even) words, pairing
/// words 0 & 2 and words 4 & 6.
fn logical_stage(placement: Placement, strategy: Strategy) -> ProblemSpec {
    ProblemSpec {
        arch: Arch::GeminiLogical,
        strategy,
        knobs: Knobs::default(),
        problem: Problem::CzStage {
            placement,
            initial: placed(&[
                (0, loc(0, 0)),
                (1, loc(2, 0)),
                (2, loc(4, 0)),
                (3, loc(6, 0)),
            ]),
            pairs: vec![(0, 1), (2, 3)],
            blocked: Vec::new(),
            future: Vec::new(),
        },
        budget: BUDGET,
    }
}

/// A CZ stage on the physical arch, with a spectator atom next to the pairs.
fn physical_stage(placement: Placement, strategy: Strategy) -> ProblemSpec {
    ProblemSpec {
        arch: Arch::GeminiPhysical,
        strategy,
        knobs: Knobs::default(),
        problem: Problem::CzStage {
            placement,
            initial: placed(&[
                (0, loc(0, 0)),
                (1, loc(2, 0)),
                (2, loc(0, 1)),
                (3, loc(2, 1)),
                (4, loc(0, 2)),
            ]),
            pairs: vec![(0, 1), (2, 3)],
            blocked: Vec::new(),
            future: Vec::new(),
        },
        budget: BUDGET,
    }
}

fn with_future(mut spec: ProblemSpec, layers: Vec<Vec<(u32, u32)>>) -> ProblemSpec {
    if let Problem::CzStage { future, .. } = &mut spec.problem {
        *future = layers;
    }
    spec
}

fn cz_cases() -> Vec<Case> {
    let placements: [(&str, Placement, Strategy); 4] = [
        (
            "single_heuristic",
            Placement::SingleHeuristic { candidates: None },
            Strategy::AStar,
        ),
        ("loose_goal", Placement::LooseGoal, Strategy::Ids),
        ("nohome", Placement::NoHome, Strategy::Entropy),
        (
            "receding_horizon",
            Placement::RecedingHorizon,
            Strategy::Ids,
        ),
    ];
    let mut cases = Vec::new();
    for (name, placement, strategy) in placements {
        cases.push(case(
            format!("cz/{name}/logical"),
            logical_stage(placement.clone(), strategy),
        ));
        cases.push(case(
            format!("cz/{name}/physical"),
            physical_stage(placement.clone(), strategy),
        ));
        cases.push(case(
            format!("cz/{name}/physical_with_future"),
            with_future(
                physical_stage(placement.clone(), strategy),
                vec![vec![(0, 3)], vec![(1, 2)]],
            ),
        ));
        // The `cz/{name}/mismatched_lengths` cases (controls and targets of
        // different lengths) were retired in Epic 3A.0: a stage is a list of
        // pairs, so a mismatch can no longer be expressed.
    }
    // Loose goal with spectators already facing each other, or facing a pair
    // qubit, across a CZ word pair. The goal itself forbids two spectators on
    // partner sites, so these cover that rule. `solve_loose_goal` used to run
    // an accidental-CZ cleanup leg on solved results; it checked the same
    // predicate against the same partner map, never fired (verified by
    // instrumenting it), and was deleted in Epic 2A.
    let loose = |initial: &[(u32, Loc)], arch| ProblemSpec {
        arch,
        problem: Problem::CzStage {
            placement: Placement::LooseGoal,
            initial: placed(initial),
            pairs: vec![(0, 1)],
            blocked: Vec::new(),
            future: Vec::new(),
        },
        ..logical_stage(Placement::LooseGoal, Strategy::Ids)
    };
    cases.push(case(
        "cz/loose_goal/logical_spectators_facing",
        loose(
            &[
                (0, loc(0, 0)),
                (1, loc(2, 0)),
                (2, loc(4, 0)),
                (3, loc(5, 0)),
            ],
            Arch::GeminiLogical,
        ),
    ));
    cases.push(case(
        "cz/loose_goal/logical_spectator_facing_pair_qubit",
        loose(
            &[(0, loc(0, 0)), (1, loc(2, 0)), (2, loc(3, 0))],
            Arch::GeminiLogical,
        ),
    ));
    cases.push(case(
        "cz/loose_goal/physical_spectators_facing",
        loose(
            &[
                (0, loc(0, 0)),
                (1, loc(2, 0)),
                (2, loc(4, 3)),
                (3, loc(5, 3)),
                (4, loc(1, 0)),
            ],
            Arch::GeminiPhysical,
        ),
    ));
    // NoHome with an atom off its home word, so the return phase runs.
    cases.push(case(
        "cz/nohome/logical_with_returner",
        ProblemSpec {
            problem: Problem::CzStage {
                placement: Placement::NoHome,
                initial: placed(&[
                    (0, loc(1, 0)),
                    (1, loc(2, 0)),
                    (2, loc(4, 0)),
                    (3, loc(6, 0)),
                ]),
                pairs: vec![(0, 1), (2, 3)],
                blocked: Vec::new(),
                future: Vec::new(),
            },
            ..logical_stage(Placement::NoHome, Strategy::Entropy)
        },
    ));
    // NoHome mirrored, as the default pipeline runs it under palindrome.
    cases.push(case(
        "cz/nohome/logical_mirrored",
        logical_stage(Placement::NoHome, Strategy::Entropy).knobs(Knobs {
            backwards_search: true,
            ..Knobs::default()
        }),
    ));
    cases
}

fn anticipate_cases() -> Vec<Case> {
    let instance = |name: &str| {
        instances()
            .into_iter()
            .find(|i| i.name == name)
            .expect("instance exists")
    };
    let cycle = instance("logical_cycle");
    let congested = instance("physical_congested");
    let on = |i: &Instance, strategy| route(i.arch, strategy, i.initial.clone(), i.target.clone());
    // Candidate placements for the logical stage's first pair (qubits 0 & 1).
    // Today the first candidate that solves wins, so order alone decides the
    // output, even when a cheaper candidate comes later. Epic 4 changes that
    // on purpose.
    let move_control = placed(&[
        (0, loc(3, 0)),
        (1, loc(2, 0)),
        (2, loc(4, 0)),
        (3, loc(6, 0)),
    ]);
    let move_target = placed(&[
        (0, loc(0, 0)),
        (1, loc(1, 0)),
        (2, loc(4, 0)),
        (3, loc(6, 0)),
    ]);
    // Both atoms travel to a distant word pair: solvable, but costlier.
    let move_both_far = placed(&[
        (0, loc(8, 0)),
        (1, loc(9, 0)),
        (2, loc(4, 0)),
        (3, loc(6, 0)),
    ]);
    let single_pair = |candidates: Vec<Placed>| ProblemSpec {
        problem: Problem::CzStage {
            placement: Placement::SingleHeuristic {
                candidates: Some(candidates),
            },
            initial: placed(&[
                (0, loc(0, 0)),
                (1, loc(2, 0)),
                (2, loc(4, 0)),
                (3, loc(6, 0)),
            ]),
            pairs: vec![(0, 1)],
            blocked: Vec::new(),
            future: Vec::new(),
        },
        ..logical_stage(
            Placement::SingleHeuristic { candidates: None },
            Strategy::AStar,
        )
    };
    vec![
        // Frontier bound-wiring (Epic 2B). On logical_cycle, IDS finds 7
        // layers and the cascade's A* refinement finds 6. The refinement is
        // gated by the completion bound by default since Epic 2B, part 3; the
        // ungated runs are `bound/cascade_gate/*/ungated`.
        case(
            "anticipate/cascade_memory/ids",
            on(&cycle, Strategy::CascadeIds),
        ),
        case(
            "anticipate/cascade_memory/entropy_bounded",
            on(&cycle, Strategy::CascadeEntropy).knobs(Knobs {
                completion_bound: true,
                ..Knobs::default()
            }),
        ),
        // P&R resume (Epic 2B). A* runs out of budget on physical_congested,
        // and today the fallback restarts Push and Rotate from the initial
        // placement, discarding the search's partial progress.
        case(
            "anticipate/pr_resume/restart_from_initial",
            on(&congested, Strategy::AStar).knobs(Knobs {
                fallback_push_rotate: true,
                ..Knobs::default()
            }),
        ),
        // The cascade bound gate (Epic 2B), now the default, so these match the
        // two cascade-memory cases above; the ungated refinement is pinned by
        // `bound/cascade_gate/*/ungated` below.
        case(
            "bound/cascade_gate/logical_cycle/cascade_ids",
            on(&cycle, Strategy::CascadeIds).knobs(Knobs {
                cascade_bound: Some(true),
                ..Knobs::default()
            }),
        ),
        case(
            "bound/cascade_gate/logical_cycle/cascade_entropy_bounded",
            on(&cycle, Strategy::CascadeEntropy).knobs(Knobs {
                cascade_bound: Some(true),
                completion_bound: true,
                ..Knobs::default()
            }),
        ),
        case(
            "bound/cascade_gate/physical_congested/cascade_ids",
            on(&congested, Strategy::CascadeIds).knobs(Knobs {
                cascade_bound: Some(true),
                ..Knobs::default()
            }),
        ),
        case(
            "bound/cascade_gate/logical_cycle/cascade_ids/ungated",
            on(&cycle, Strategy::CascadeIds).knobs(Knobs {
                cascade_bound: Some(false),
                ..Knobs::default()
            }),
        ),
        case(
            "bound/cascade_gate/logical_cycle/cascade_entropy_bounded/ungated",
            on(&cycle, Strategy::CascadeEntropy).knobs(Knobs {
                cascade_bound: Some(false),
                completion_bound: true,
                ..Knobs::default()
            }),
        ),
        // A loose goal is set-valued, so the gate must not engage: the two
        // blocks below must be identical.
        case(
            "bound/cascade_gate/loose_goal/off",
            ProblemSpec {
                knobs: Knobs {
                    cascade_bound: Some(false),
                    ..Knobs::default()
                },
                ..logical_stage(Placement::LooseGoal, Strategy::CascadeIds)
            },
        ),
        case(
            "bound/cascade_gate/loose_goal/on",
            ProblemSpec {
                knobs: Knobs {
                    cascade_bound: Some(true),
                    ..Knobs::default()
                },
                ..logical_stage(Placement::LooseGoal, Strategy::CascadeIds)
            },
        ),
        // Candidate ranking (Epic 4): first-solve-wins.
        case(
            "anticipate/candidate_order/move_control_first",
            single_pair(vec![move_control.clone(), move_target.clone()]),
        ),
        case(
            "anticipate/candidate_order/move_target_first",
            single_pair(vec![move_target.clone(), move_control.clone()]),
        ),
        case(
            "anticipate/candidate_order/costly_first",
            single_pair(vec![move_both_far, move_control, move_target]),
        ),
    ]
}
