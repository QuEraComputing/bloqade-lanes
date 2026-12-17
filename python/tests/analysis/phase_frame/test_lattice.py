from fractions import Fraction

from kirin import ir, types

from bloqade.lanes.analysis.phase_frame import (
    Phase,
    PhaseFrame,
    PhaseFrameBottom,
    PhaseFrameTop,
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
