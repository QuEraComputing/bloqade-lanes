//! Shared primitive types reused by every search driver.
//!
//! Stateless data structures (`Config`, `SearchGraph`, `MoveSet`,
//! `LaneIndex`, `DistanceTable`) plus per-search context types
//! (`SearchContext`, `SearchState`, `MoveCandidate`) and the
//! deterministic tie-break comparators (`ordering`).

pub(crate) mod bus_grid_maps;
pub mod config;
pub mod context;
pub mod distance;
pub mod graph;
pub(crate) mod inputs;
pub mod lane_index;
pub(crate) mod ordering;
pub mod path;
pub(crate) mod reverse_lane_graph;
pub mod weighted_distance;
