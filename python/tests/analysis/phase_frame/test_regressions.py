"""Regression tests for the phase-frame analysis's grouping helpers, the
``Phase`` value, and the frame a ``move.Load`` resumes from.

The rewrite-level counterparts, with statevector checks, are in
``tests/rewrite/test_eliminate_local_rz_regressions.py``.
"""

from __future__ import annotations

from fractions import Fraction

from kirin import ir, types

from bloqade.lanes.analysis.atom import AtomInterpreter, AtomStateData
from bloqade.lanes.analysis.phase_frame import (
    Phase,
    PhaseFrame,
    PhaseFrameAnalysis,
    PhaseFrameUntracked,
)
from bloqade.lanes.arch.gemini.logical import get_arch_spec
from bloqade.lanes.dialects import move
from bloqade.lanes.prelude import kernel
from bloqade.lanes.types import State

A = move.LocationAddress(0, 0)
B = move.LocationAddress(2, 0)
C = move.LocationAddress(4, 0)
EMPTY = move.LocationAddress(6, 0)

QUARTER = Phase(Fraction(1, 4))
HALF = Phase(Fraction(1, 2))


def _symbol(name: str) -> ir.SSAValue:
    value = ir.TestValue(types.Float)
    value.name = name
    return value


# --- grouping ------------------------------------------------------------------


def test_groups_follow_first_appearance_and_keep_the_given_location_order():
    atoms = AtomStateData.new({0: A, 1: B, 2: C})
    frame = PhaseFrame({0: QUARTER, 2: QUARTER, 1: HALF})

    groups = PhaseFrameAnalysis.groups_at(frame, atoms, (C, B, EMPTY, A))

    assert [(g.phase, g.locations) for g in groups] == [
        (QUARTER, (C, A, EMPTY)),  # the empty site joins the first group
        (HALF, (B,)),
    ]


def test_groups_over_only_empty_sites_are_one_zero_group():
    atoms = AtomStateData.new({0: A})
    frame = PhaseFrame({0: QUARTER})

    (group,) = PhaseFrameAnalysis.groups_at(frame, atoms, (EMPTY,))

    assert group.phase.is_zero and group.locations == (EMPTY,)


def test_atoms_with_and_without_a_phase_form_separate_groups():
    """A zero-phase atom is a group of its own when others carry a phase: an
    ``R`` over both must split, one half unshifted."""
    atoms = AtomStateData.new({0: A, 1: B})
    frame = PhaseFrame({1: QUARTER})

    groups = PhaseFrameAnalysis.groups_at(frame, atoms, (A, B))

    assert [(g.phase.is_zero, g.locations) for g in groups] == [
        (True, (A,)),
        (False, (B,)),
    ]


def test_drain_groups_order_atoms_by_id_and_skip_atoms_no_longer_held():
    atoms = AtomStateData.new({0: C, 1: A, 3: B})
    frame = PhaseFrame({3: QUARTER, 0: QUARTER, 1: HALF, 7: HALF})

    groups = PhaseFrameAnalysis.drain_groups(frame, atoms)

    assert [(g.phase, g.locations) for g in groups] == [
        (QUARTER, (C, B)),  # atoms 0 and 3, in id order
        (HALF, (A,)),  # atom 7 is not in the state
    ]


# --- Phase ---------------------------------------------------------------------


def test_phase_equality_and_hash_ignore_symbol_order_and_whole_turns():
    x, y = _symbol("x"), _symbol("y")
    left = Phase(Fraction(1, 8), ((x, 1), (y, 2)))
    right = Phase(Fraction(9, 8), ((y, 2), (x, 1)))

    assert left == right
    assert hash(left) == hash(right)
    assert len({left: None, right: None}) == 1


def test_phase_symbol_counts_must_match_exactly():
    x = _symbol("x")
    assert Phase(symbols=((x, 1),)) != Phase(symbols=((x, 2),))
    assert Phase(Fraction(1, 4), ((x, 1),)) != Phase(symbols=((x, 1),))
    assert not Phase(symbols=((x, 1),)).is_zero


def test_a_frame_with_only_whole_turns_equals_the_empty_frame():
    frame = PhaseFrame({0: Phase(Fraction(1)), 1: Phase(Fraction(-2))})
    assert not frame
    assert frame.is_structurally_equal(PhaseFrame())
    assert frame.join(PhaseFrame()).is_structurally_equal(PhaseFrame())


# --- where a Load resumes from ---------------------------------------------------


def _frames(mt: ir.Method):
    atom_frame, _ = AtomInterpreter(mt.dialects, arch_spec=get_arch_spec()).run(mt)
    analysis = PhaseFrameAnalysis(mt.dialects, atom_entries=atom_frame.entries)
    frame, _ = analysis.run(mt)
    return frame, analysis


@kernel
def _store_rz_end_measure_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    move.store(s1)
    s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
    move.end_measure(s2, zone_addresses=(move.ZoneAddress(0),))
    s3 = move.load()
    move.store(s3)


def test_a_load_after_an_end_measure_resumes_from_the_measured_frame():
    """The behaviour the ``Measure`` and barrier cases below should match:
    ``EndMeasure`` sets ``stored`` as ``AtomInterpreter`` sets its state."""
    mt = _store_rz_end_measure_load
    frame, _ = _frames(mt)
    last_load = [s for s in mt.callable_region.walk() if isinstance(s, move.Load)][-1]
    resumed = frame.get(last_load.result)
    assert isinstance(resumed, PhaseFrame) and not resumed  # A was measured


@kernel
def _rz_store_measure_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
    move.store(s2)
    move.local_r(s2, 0.0, 0.0, location_addresses=(A,))  # -> move.Measure
    s3 = move.load()
    move.store(s3)


def test_a_load_after_a_measure_resumes_from_the_measured_frame():
    """``AtomInterpreter.measure_impl`` sets the state a ``Load`` sees, as
    ``EndMeasure`` does; the phase-frame ``measure`` rule does not set
    ``stored``. Here A is measured, so the ``Load`` must resume with nothing
    pending, not with the 0.25 stored before the measurement. (Harmless for a
    measured atom; on a multi-zone spec it loses an unmeasured atom's phase,
    see the rewrite-level test.) There is no ``move.measure`` wrapper, so a
    placeholder gate is swapped for one."""
    mt = _rz_store_measure_load.similar()
    placeholder = next(
        s for s in mt.callable_region.walk() if isinstance(s, move.LocalR)
    )
    measure = move.Measure(
        placeholder.current_state, zone_addresses=(move.ZoneAddress(0),)
    )
    measure.insert_before(placeholder)
    placeholder.result.replace_by(measure.result)
    placeholder.delete()

    frame, _ = _frames(mt)
    measured = frame.get(measure.result)
    last_load = [s for s in mt.callable_region.walk() if isinstance(s, move.Load)][-1]
    resumed = frame.get(last_load.result)
    assert isinstance(measured, PhaseFrame) and not measured
    assert isinstance(resumed, PhaseFrame)
    assert resumed.is_structurally_equal(measured), resumed


@kernel
def _subroutine(state: State):
    move.store(state)


@kernel
def _rz_store_barrier_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
    move.store(s2)
    _subroutine(s2)
    s3 = move.load()
    move.store(s3)


def test_a_load_after_a_call_resumes_untracked():
    """The ``func.Invoke`` is a barrier, so the analysis drains A's 0.25
    just before it. The ``Load`` must not pick the 0.25 up again from the
    ``Store`` before the call, which the rewrite would apply a second time;
    and since the atom analysis cannot see what the callee stored, it
    resumes untracked rather than from an empty frame on stale atoms."""
    mt = _rz_store_barrier_load
    frame, analysis = _frames(mt)
    assert analysis.barriers and analysis.drains, "the call should be a barrier"
    last_load = [s for s in mt.callable_region.walk() if isinstance(s, move.Load)][-1]
    resumed = frame.get(last_load.result)
    assert isinstance(resumed, PhaseFrameUntracked), resumed
