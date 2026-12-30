from fractions import Fraction

from kirin import ir, types

from bloqade.lanes.analysis.phase_frame import (
    Phase,
    PhaseFrame,
    PhaseFrameBottom,
    PhaseFrameTop,
    PhaseFrameUntracked,
)


def _symbol(name: str) -> ir.SSAValue:
    value = ir.TestValue(types.Float)
    value.name = name
    return value


def test_constant_phases_add_exactly_in_any_order():
    """Float addition is not associative; the phase must be, or two atoms that
    saw the same rotations in a different order would split a gate."""
    a, b, c = (Phase(Fraction(x)) for x in (0.1, 0.2, 0.3))
    assert (a + b) + c == a + (b + c)
    assert (0.1 + 0.2) + 0.3 != 0.1 + (0.2 + 0.3)  # what Fraction avoids


def test_constant_part_is_reduced_mod_one_turn():
    assert (Phase(Fraction(3, 4)) + Phase(Fraction(1, 4))).is_zero
    assert Phase(Fraction(5, 4)) == Phase(Fraction(1, 4))
    assert Phase(Fraction(-1, 4)) == Phase(Fraction(3, 4))


def test_symbolic_phases_compare_as_a_multiset():
    x, y = _symbol("x"), _symbol("y")
    px = Phase(symbols=((x, 1),))
    py_ = Phase(symbols=((y, 1),))
    assert px + py_ == py_ + px
    assert hash(px + py_) == hash(py_ + px)
    assert px + px == Phase(symbols=((x, 2),))
    assert px + px != px


def test_symbols_that_cancel_leave_no_phase():
    """``Phase.reflect`` negates a symbol, so a later rotation can cancel it."""
    x = Phase(symbols=((_symbol("x"), 1),))
    cancelled = x + x.reflect(Phase.zero())
    assert cancelled.is_zero
    assert cancelled == Phase.zero()
    assert hash(cancelled) == hash(Phase.zero())


def test_reflect_mirrors_a_phase_about_a_constant_one():
    eighth, quarter = Phase(Fraction(1, 8)), Phase(Fraction(1, 4))
    assert eighth.reflect(eighth) == eighth
    assert eighth.reflect(Phase.zero()) == Phase(Fraction(7, 8))
    assert eighth.reflect(quarter) == Phase(Fraction(3, 8))
    assert eighth.reflect(quarter).reflect(quarter) == eighth

    x = _symbol("x")
    assert Phase(Fraction(1, 8), ((x, 2),)).reflect(quarter) == Phase(
        Fraction(3, 8), ((x, -2),)
    )


def test_frame_reflects_only_the_atoms_named():
    eighth = Phase(Fraction(1, 8))
    frame = PhaseFrame({0: eighth, 1: eighth}).reflect([0, 2], eighth)
    # Atom 2 had no phase, which is a phase of zero: 2 * 1/8 - 0.
    assert dict(frame.phases) == {0: eighth, 1: eighth, 2: Phase(Fraction(1, 4))}


def test_frame_never_stores_a_zero_phase():
    frame = PhaseFrame({0: Phase(Fraction(1, 4))}).add([0], Phase(Fraction(3, 4)))
    assert not frame
    assert frame[0].is_zero


def test_join_keeps_equal_frames_and_tops_different_ones():
    quarter = PhaseFrame({0: Phase(Fraction(1, 4))})
    assert quarter.join(PhaseFrame({0: Phase(Fraction(1, 4))})).is_structurally_equal(
        quarter
    )
    assert isinstance(quarter.join(PhaseFrame()), PhaseFrameTop)
    assert quarter.join(PhaseFrameBottom()) is quarter
    assert PhaseFrameBottom().join(quarter) is quarter


def test_untracked_sits_between_the_empty_frame_and_top():
    """Untracked promises only that nothing is pending. An empty frame keeps
    that promise; a pending phase breaks it, so the two join to top rather
    than to an untracked state that would silently drop the phase."""
    untracked = PhaseFrameUntracked()
    quarter = PhaseFrame({0: Phase(Fraction(1, 4))})

    assert PhaseFrame().is_subseteq(untracked)
    assert not untracked.is_subseteq(PhaseFrame())
    assert not quarter.is_subseteq(untracked)
    assert not untracked.is_subseteq(quarter)
    assert PhaseFrameBottom().is_subseteq(untracked)
    assert untracked.is_subseteq(PhaseFrameTop())

    assert PhaseFrame().join(untracked) is untracked
    assert untracked.join(PhaseFrame()) is untracked
    assert isinstance(quarter.join(untracked), PhaseFrameTop)
    assert untracked.meet(PhaseFrame()).is_structurally_equal(PhaseFrame())
    assert isinstance(quarter.meet(untracked), PhaseFrameBottom)
