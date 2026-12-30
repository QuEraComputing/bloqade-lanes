//! The checks every solver entry point runs on what the caller passed.

use bloqade_lanes_bytecode_core::arch::addr::LocationAddr;

use crate::primitives::config::{
    Config, ConfigError, validate_initial_locations, validate_target_assignment,
};
use crate::primitives::lane_index::LaneIndex;

/// A solve request that has passed [`check_inputs`].
#[derive(Debug)]
pub(crate) struct Inputs {
    /// Where each atom starts.
    pub root: Config,
    /// Where each atom should end, in the caller's order.
    pub target: Vec<(u32, LocationAddr)>,
    /// The blocked locations that exist. Nothing can be at the others, so they
    /// block nothing.
    pub blocked: Vec<LocationAddr>,
    /// Whether every atom starts, and should end, at a location that exists.
    ///
    /// **If not, return an unsolvable result without searching.** No atom can
    /// be at such a location, so that verdict is a proof. The locations in
    /// `root` may not be the caller's: packing an out-of-range one can turn it
    /// into a real one.
    pub locations_exist: bool,
}

/// Check a request before anything else looks at it.
///
/// Every entry point calls this, so that they all agree on which requests are
/// malformed and which are unsolvable. It looks at the caller's addresses,
/// which a [`Config`] or [`LocationAddr::encode`] would truncate. An entry
/// point with no fixed target passes an empty one.
///
/// # Errors
///
/// Returns [`ConfigError`] for a malformed request: a qubit listed twice, or
/// two qubits at one location, in `initial` or in `target`. That holds even if
/// the location does not exist.
pub(crate) fn check_inputs(
    index: &LaneIndex,
    initial: impl IntoIterator<Item = (u32, LocationAddr)>,
    target: impl IntoIterator<Item = (u32, LocationAddr)>,
    blocked: impl IntoIterator<Item = LocationAddr>,
) -> Result<Inputs, ConfigError> {
    let initial: Vec<(u32, LocationAddr)> = initial.into_iter().collect();
    let target: Vec<(u32, LocationAddr)> = target.into_iter().collect();

    let root = Config::new(initial.iter().copied())?;
    validate_initial_locations(initial.iter().copied())?;
    validate_target_assignment(&target)?;

    Ok(Inputs {
        locations_exist: initial
            .iter()
            .chain(&target)
            .all(|(_, loc)| index.contains_location(loc)),
        blocked: blocked
            .into_iter()
            .filter(|loc| index.contains_location(loc))
            .collect(),
        root,
        target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{example_arch_json, loc};
    use bloqade_lanes_bytecode_core::arch::types::ArchSpec;

    /// Two words of ten sites.
    fn index() -> LaneIndex {
        LaneIndex::new(ArchSpec::from_json(example_arch_json()).unwrap())
    }

    #[test]
    fn a_well_formed_request_passes_through() {
        let initial = [(1, loc(0, 1)), (0, loc(0, 0))];
        let target = [(1, loc(1, 1)), (0, loc(1, 0))];
        let inputs = check_inputs(&index(), initial, target, [loc(0, 9)]).unwrap();
        assert_eq!(inputs.root, Config::new(initial).unwrap());
        assert_eq!(inputs.target, target);
        assert_eq!(inputs.blocked, [loc(0, 9)]);
        assert!(inputs.locations_exist);
    }

    /// Sites and words past the end, and addresses that would alias a real
    /// location once packed.
    #[test]
    fn nonexistent_locations_are_found_at_either_end() {
        let index = index();
        let good = [(0, loc(0, 0)), (1, loc(0, 1))];
        let zone = LocationAddr {
            zone_id: 256,
            ..loc(0, 5)
        };
        for nowhere in [loc(0, 10), loc(2, 0), loc(0, 65536), loc(65536, 0), zone] {
            let bad = [(0, loc(0, 0)), (1, nowhere)];
            for (initial, target) in [(bad, good), (good, bad), (bad, bad)] {
                let inputs = check_inputs(&index, initial, target, []).unwrap();
                assert!(!inputs.locations_exist, "{initial:?} -> {target:?}");
            }
            let inputs = check_inputs(&index, good, good, [nowhere, loc(0, 3)]).unwrap();
            assert!(inputs.locations_exist, "a blocked location is not an atom");
            assert_eq!(inputs.blocked, [loc(0, 3)]);
        }
    }

    #[test]
    fn malformed_requests_are_errors_even_at_nonexistent_locations() {
        let index = index();
        let good = [(0, loc(0, 0)), (1, loc(0, 1))];
        for at in [loc(0, 5), loc(0, 10)] {
            let shared = [(0, at), (1, at)];
            assert!(matches!(
                check_inputs(&index, shared, good, []),
                Err(ConfigError::DuplicateOccupancy { qubits: (0, 1), .. })
            ));
            assert!(matches!(
                check_inputs(&index, good, shared, []),
                Err(ConfigError::DuplicateTargetLocation { qubits: (0, 1), .. })
            ));
            let twice = [(0, at), (0, loc(0, 6))];
            assert!(matches!(
                check_inputs(&index, twice, good, []),
                Err(ConfigError::DuplicateQubitId { qubit_id: 0 })
            ));
            assert!(matches!(
                check_inputs(&index, good, twice, []),
                Err(ConfigError::DuplicateTargetQubit { qubit_id: 0 })
            ));
        }
    }
}
