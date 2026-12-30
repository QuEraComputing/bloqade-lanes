"""Tests for the move-level Rz elimination (issue #1105).

Hand-built move programs run against the logical Gemini spec, where
``LocationAddress(word, site)`` names a site and ``WordLaneAddress(0, 0, 0)``
moves the atom at word 0 to word 1. Exactness is checked separately, end to
end, by comparing statevectors of programs with no terminal measurement: there
the residual frame is written back, so the rewritten program must equal the
original up to a global phase.
"""

from __future__ import annotations

import math
import warnings

import bloqade.squin as squin
import numpy as np
import pytest
from bloqade.decoders.dialects import annotate
from bloqade.pyqrack.device import StackMemorySimulator
from kirin import interp, ir
from kirin.decl import statement
from kirin.dialects import cf, func, ilist, py
from kirin.lowering.python.binding import wraps

from bloqade.lanes.analysis.phase_frame import DrainConflicts, PhaseFrameError
from bloqade.lanes.analysis.phase_frame.analysis import touches_state
from bloqade.lanes.analysis.placement import PalindromePlacementStrategy
from bloqade.lanes.arch.gemini.logical import get_arch_spec as get_logical_arch_spec
from bloqade.lanes.arch.gemini.physical import (
    get_arch_spec as get_physical_arch_spec,
)
from bloqade.lanes.bytecode.encoding import WordLaneAddress
from bloqade.lanes.dialects import move, steane713
from bloqade.lanes.dialects.steane713 import extensions
from bloqade.lanes.heuristics.logical.layout import LogicalLayoutHeuristic
from bloqade.lanes.heuristics.logical.placement import LogicalPlacementStrategyNoHome
from bloqade.lanes.heuristics.physical.layout import (
    PhysicalLayoutHeuristicGraphPartitionCenterOut,
)
from bloqade.lanes.heuristics.physical.placement import PhysicalPlacementStrategy
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.lanes.passes import SequentialPlacePass
from bloqade.lanes.prelude import kernel
from bloqade.lanes.rewrite.eliminate_local_rz import EliminateLocalRz
from bloqade.lanes.rewrite.transversal import steane_star_theta
from bloqade.lanes.transform import (
    LogicalNativeToPlace,
    LogicalPipeline,
    MoveToSquinLogical,
    MoveToSquinPhysical,
    PhysicalPipeline,
    PlaceToMove,
)
from bloqade.lanes.transform.pipeline import transversal_rewrites
from bloqade.lanes.types import State

from .._squin_to_move_helper import squin_to_move
from ..validation._steane_kernel import kernel as steane_kernel

# --- a stateful statement the pass has no rule for ---------------------------

_opaque_dialect = ir.Dialect("lanes.test_opaque")


@statement(dialect=_opaque_dialect)
class Opaque(move.StatefulStatement):
    """Stands in for an arch extension such as ``gemini.logical.SiteBusMove``."""


@wraps(Opaque)
def opaque(current_state: State) -> State: ...


@_opaque_dialect.register(key="atom")
class _OpaqueAtoms(interp.MethodTable):
    # Phase-neutral to the atom analysis, so atoms stay resolvable after it:
    # what is under test is the phase-frame analysis refusing it.
    @interp.impl(Opaque)
    def opaque(self, interp_, frame, stmt: Opaque):
        return (frame.get(stmt.current_state).copy(),)


@statement(dialect=_opaque_dialect)
class Untraceable(move.StatefulStatement):
    """An extension the atom analysis has no rule for either, as is the case for
    ``gemini.logical.SiteBusMove``: the state after it is unresolved."""


@wraps(Untraceable)
def untraceable(current_state: State) -> State: ...


kernel = kernel.add(annotate).add(_opaque_dialect)

A = move.LocationAddress(0, 0)
B = move.LocationAddress(2, 0)
A_MOVED = move.LocationAddress(1, 0)
Z = move.ZoneAddress(0)


def _run(mt: ir.Method, **kwargs) -> ir.Method:
    kwargs.setdefault("no_raise", False)
    EliminateLocalRz(mt.dialects, arch_spec=get_logical_arch_spec(), **kwargs)(mt)
    return mt


def _stmts(mt: ir.Method, kind) -> list:
    return [stmt for stmt in mt.callable_region.walk() if isinstance(stmt, kind)]


def _const(value: ir.SSAValue) -> float:
    owner = value.owner
    assert isinstance(owner, py.Constant), owner
    return float(owner.value.unwrap())


def _rz(mt: ir.Method) -> list:
    return _stmts(mt, (move.LocalRz, move.GlobalRz))


# --- absorption --------------------------------------------------------------


def test_local_rz_is_absorbed_into_the_next_local_r():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        move.store(s2)
        s3 = move.local_r(s2, 0.0, 0.5, location_addresses=(A,))
        future = move.end_measure(s3, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    _run(main)

    assert not _rz(main)
    (local_r,) = _stmts(main, move.LocalR)
    # 0 - 1/4, reduced mod one turn.
    assert _const(local_r.axis_angle) == 0.75
    # fill's state has no Store of its own here, so the deleted Rz's Store is
    # kept, now storing the state the Rz consumed.
    (store,) = _stmts(main, move.Store)
    assert isinstance(store.current_state.owner, move.Fill)


def test_a_store_repeating_the_one_just_before_it_goes():
    # PlaceToMove's shape: every state is stored as it is emitted.
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        move.store(s1)
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        move.store(s2)
        s3 = move.local_r(s2, 0.0, 0.5, location_addresses=(A,))
        future = move.end_measure(s3, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    _run(main)

    assert not _rz(main)
    (store,) = _stmts(main, move.Store)
    assert isinstance(store.current_state.owner, move.Fill)


def test_a_store_with_another_store_before_it_is_kept():
    """Dropping the Rz's ``Store`` here would leave the stale ``store(s0)``
    as the state the last ``Load`` sees, which holds no atom."""

    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        move.store(s1)
        move.store(s0)  # stale, but harmless: the next store supersedes it
        move.store(s2)
        s3 = move.local_r(move.load(), 0.0, 0.5, location_addresses=(A,))
        future = move.end_measure(s3, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    _run(main)

    assert not _rz(main)
    stores = _stmts(main, move.Store)
    assert len(stores) == 3
    assert isinstance(stores[1].current_state.owner, move.Load)
    assert stores[-1].current_state is stores[0].current_state
    assert isinstance(stores[-1].current_state.owner, move.Fill)


def test_a_load_of_a_state_the_chain_has_moved_past_is_refused():
    """The ``Load`` resumes from ``s1``, but the Rz already moved the chain on
    to ``s2``: frames would follow ``s1`` while the hardware has applied the
    Rz, so the pass refuses rather than guess."""

    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        move.store(s1)
        s3 = move.local_r(move.load(), 0.0, 0.5, location_addresses=(A,))
        move.store(s3)
        move.store(s2)

    with pytest.raises(PhaseFrameError, match="moved past"):
        _run(main)


def test_a_forked_state_chain_is_refused():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.local_r(s1, 0.0, 0.5, location_addresses=(A,))
        move.store(s3)

    with pytest.raises(PhaseFrameError, match="not the latest one"):
        _run(main)


def test_phase_follows_the_moved_atom_and_splits_a_disagreeing_local_r():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A, B))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.move(s2, lanes=(WordLaneAddress(0, 0, 0),))
        # The atom that took the Rz now sits at A_MOVED; B never took one.
        s4 = move.local_r(s3, 0.0, 0.25, location_addresses=(A_MOVED, B))
        future = move.end_measure(s4, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=B)

    _run(main)

    assert not _rz(main)
    shifted, unshifted = _stmts(main, move.LocalR)
    assert shifted.location_addresses == (A_MOVED,)
    assert _const(shifted.axis_angle) == 0.75
    assert unshifted.location_addresses == (B,)
    assert _const(unshifted.axis_angle) == 0.0
    # The split gates are chained in order on the state.
    assert unshifted.current_state is shifted.result


def test_global_rz_is_absorbed_and_a_uniform_global_r_stays_global():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A, B))
        s2 = move.global_rz(s1, 0.25)
        s3 = move.global_r(s2, 0.0, 0.5)
        future = move.end_measure(s3, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    _run(main)

    assert not _rz(main)
    assert not _stmts(main, move.LocalR)
    (global_r,) = _stmts(main, move.GlobalR)
    assert _const(global_r.axis_angle) == 0.75


def _non_uniform_global_r():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A, B))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.global_r(s2, 0.0, 0.25)
        s4 = move.local_r(s3, 0.0, 0.25, location_addresses=(A,))
        future = move.end_measure(s4, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    return main


def test_non_uniform_global_r_splits_into_local_r_over_every_atom():
    main = _run(_non_uniform_global_r())

    assert not _rz(main)
    assert not _stmts(main, move.GlobalR)
    split_a, split_b, later = _stmts(main, move.LocalR)
    assert (split_a.location_addresses, _const(split_a.axis_angle)) == ((A,), 0.75)
    assert (split_b.location_addresses, _const(split_b.axis_angle)) == ((B,), 0.0)
    # Splitting keeps the frame pending, so the next gate on A is shifted too.
    assert _const(later.axis_angle) == 0.75


def test_drain_policy_keeps_the_global_r_and_emits_local_rz():
    main = _run(_non_uniform_global_r(), policy=DrainConflicts())

    (local_rz,) = _stmts(main, move.LocalRz)
    (global_r,) = _stmts(main, move.GlobalR)
    assert local_rz.location_addresses == (A,)
    assert _const(local_rz.rotation_angle) == 0.25
    assert global_r.current_state is local_rz.result
    assert _const(global_r.axis_angle) == 0.0
    # The drain emptied A's frame, so the later gate runs unshifted.
    (later,) = _stmts(main, move.LocalR)
    assert _const(later.axis_angle) == 0.0


def test_symbolic_angle_stays_symbolic():
    @kernel
    def main(theta: float):
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, theta, location_addresses=(A,))
        s3 = move.local_rz(s2, theta, location_addresses=(A,))
        s4 = move.local_r(s3, 0.25, 0.5, location_addresses=(A,))
        future = move.end_measure(s4, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    (theta,) = main.callable_region.blocks[0].args[1:]
    _run(main)

    assert not _rz(main)
    (local_r,) = _stmts(main, move.LocalR)
    # 0.25 - 2 * theta
    sub = local_r.axis_angle.owner
    assert isinstance(sub, py.Sub) and _const(sub.lhs) == 0.25
    mult = sub.rhs.owner
    assert isinstance(mult, py.Mult)
    assert _const(mult.lhs) == 2.0 and mult.rhs is theta


# --- the residual ------------------------------------------------------------


def _measured_after_rz():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        future = move.end_measure(s2, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    return main


def test_residual_on_a_measured_atom_is_dropped():
    assert not _rz(_run(_measured_after_rz()))


def test_flush_residual_writes_the_frame_back_before_the_measurement():
    main = _run(_measured_after_rz(), flush_residual=True)

    (local_rz,) = _stmts(main, move.LocalRz)
    (measure,) = _stmts(main, move.EndMeasure)
    assert measure.current_state is local_rz.result
    assert _const(local_rz.rotation_angle) == 0.25


def test_a_fragment_writes_its_residual_back_at_the_end():
    """No terminating measurement: the state carries on elsewhere, so the
    pending frame is still observable and must be emitted."""

    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.local_r(s2, 0.0, 0.5, location_addresses=(A,))
        s4 = move.local_rz(s3, 0.125, location_addresses=(A,))
        move.store(s4)

    _run(main)

    (local_r,) = _stmts(main, move.LocalR)
    (local_rz,) = _stmts(main, move.LocalRz)
    (store,) = _stmts(main, move.Store)
    assert local_rz.current_state is local_r.result
    assert _const(local_rz.rotation_angle) == 0.375
    assert store.current_state is local_rz.result


def test_a_second_run_finds_nothing_to_do():
    main = _run(_non_uniform_global_r())
    result = EliminateLocalRz(
        main.dialects, arch_spec=get_logical_arch_spec(), no_raise=False
    ).unsafe_run(main)
    assert not result.has_done_something


# --- giving up ---------------------------------------------------------------


def _opaque_after_rz():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = opaque(s2)
        s4 = move.local_r(s3, 0.0, 0.5, location_addresses=(A,))
        future = move.end_measure(s4, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    return main


def test_an_unknown_stateful_statement_raises():
    with pytest.raises(PhaseFrameError, match="opaque has no phase-frame rule"):
        _run(_opaque_after_rz())


def test_an_unknown_stateful_statement_drains_under_no_raise():
    main = _run(_opaque_after_rz(), no_raise=True)

    (local_rz,) = _stmts(main, move.LocalRz)
    (barrier,) = _stmts(main, Opaque)
    assert barrier.current_state is local_rz.result
    assert _const(local_rz.rotation_angle) == 0.25
    # Draining is exact and leaves the frame empty, so the gate after the
    # barrier is not shifted a second time.
    (local_r,) = _stmts(main, move.LocalR)
    assert _const(local_r.axis_angle) == 0.0


def _rz_around_untraceable():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.local_r(s2, 0.0, 0.5, location_addresses=(A,))
        s4 = move.local_rz(s3, 0.125, location_addresses=(A,))
        s5 = untraceable(s4)
        move.store(s5)
        s6 = move.load()
        s7 = move.local_rz(s6, 0.0625, location_addresses=(A,))
        s8 = move.local_r(s7, 0.0, 0.5, location_addresses=(A,))
        future = move.end_measure(s8, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    return main


def test_a_statement_the_atom_analysis_cannot_follow_raises():
    with pytest.raises(PhaseFrameError, match="untraceable has no phase-frame rule"):
        _run(_rz_around_untraceable())


def test_rewriting_stops_after_a_statement_the_atom_analysis_cannot_follow():
    # Past it nothing knows which atom sits where, so nothing after it can be
    # rewritten. The prefix still is: its frame drains just before the
    # statement, and everything after it runs exactly as written.
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "Rz elimination skipped"
        main = _run(_rz_around_untraceable(), no_raise=True)

    (barrier,) = _stmts(main, Untraceable)
    first_r, last_r = _stmts(main, move.LocalR)
    drained, kept = _stmts(main, move.LocalRz)
    assert _const(first_r.axis_angle) == 0.75  # 0 - 0.25: absorbed
    assert barrier.current_state is drained.result
    assert drained.current_state is first_r.result
    # The whole frame pending at the barrier: 0.25 carried past the R, + 0.125.
    assert _const(drained.rotation_angle) == 0.375
    assert _const(kept.rotation_angle) == 0.0625  # after it: untouched
    assert last_r.current_state is kept.result
    assert _const(last_r.axis_angle) == 0.0


def test_initialize_with_a_pending_frame_is_a_barrier():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.logical_initialize(
            s2, thetas=(0.0,), phis=(0.0,), lams=(0.0,), location_addresses=(A,)
        )
        future = move.end_measure(s3, zone_addresses=(Z,))
        return move.get_future_result(future, zone_address=Z, location_address=A)

    with pytest.raises(PhaseFrameError, match="pending Z frame"):
        _run(main.similar())
    drained = _run(main, no_raise=True)
    (local_rz,) = _stmts(drained, move.LocalRz)
    (init,) = _stmts(drained, move.LogicalInitialize)
    assert init.current_state is local_rz.result


def _two_block_program() -> ir.Method:
    main = _measured_after_rz()
    region = main.callable_region
    (block,) = region.blocks
    ret = block.last_stmt
    assert isinstance(ret, func.Return)
    tail = ir.Block()
    region.blocks.append(tail)
    ret.detach()
    tail.stmts.append(ret)
    block.stmts.append(cf.Branch(arguments=(), successor=tail))
    return main


def test_a_state_passed_in_is_refused():
    @kernel
    def main(state: State):
        s1 = move.fill(state, location_addresses=(B,))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.local_r(s2, 0.0, 0.5, location_addresses=(A,))
        move.store(s3)

    with pytest.raises(PhaseFrameError, match="it is passed in"):
        _run(main)


def test_gating_loaded_atoms_before_any_fill_is_refused():
    @kernel
    def main():
        s0 = move.load()
        s1 = move.local_rz(s0, 0.25, location_addresses=(A,))
        s2 = move.local_r(s1, 0.0, 0.5, location_addresses=(A,))
        move.store(s2)

    with pytest.raises(PhaseFrameError, match="before any fill"):
        _run(main)


def test_a_multi_block_program_raises():
    with pytest.raises(PhaseFrameError, match="single-block"):
        _run(_two_block_program())


def test_a_multi_block_program_is_left_alone_under_no_raise():
    main = _two_block_program()
    with pytest.warns(UserWarning, match="Rz elimination skipped"):
        _run(main, no_raise=True)
    assert len(_rz(main)) == 1


def test_touches_state_reads_the_body_not_the_dialects():
    # A lanes kernel, so move is in its dialect group, but its body only
    # computes an angle.
    assert move.dialect in steane_star_theta.dialects
    assert not touches_state(steane_star_theta)

    @kernel
    def loads():
        move.store(move.load())

    assert touches_state(loads)


# --- pipelines and exactness -------------------------------------------------


def _statevector(mt: ir.Method) -> np.ndarray:
    return np.asarray(StackMemorySimulator().state_vector(mt))


def _same_state(a: np.ndarray, b: np.ndarray) -> bool:
    overlap = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return bool(abs(overlap - 1) < 1e-9)


def _no_rz(mt: ir.Method) -> bool:
    return not _rz(mt)


def test_physical_pipeline_emits_no_rz():
    @squin.kernel
    def main():
        q = squin.qalloc(3)
        squin.h(q[0])
        squin.t(q[0])
        squin.cx(q[0], q[1])
        squin.s(q[1])
        squin.broadcast.h(q)
        return squin.broadcast.measure(q)

    assert _no_rz(PhysicalPipeline().emit(main, no_raise=False))


def test_physical_pipeline_keeps_a_broadcast_x_as_one_pulse():
    """The X is a half turn, so it stays one global pulse although q[0] carries
    a phase the other two do not."""

    @squin.kernel
    def main():
        q = squin.qalloc(3)
        squin.rz(0.6, q[0])
        squin.h(q[0])
        squin.broadcast.x(q)
        squin.h(q[0])
        return squin.broadcast.measure(q)

    mt = PhysicalPipeline().emit(main, no_raise=False)

    half_turns = [
        stmt
        for stmt in _stmts(mt, (move.LocalR, move.GlobalR))
        if _const(stmt.rotation_angle) % 1 == 0.5
    ]
    assert [type(stmt) for stmt in half_turns] == [move.GlobalR]
    assert _no_rz(mt)


def test_physical_pipeline_emits_no_whole_turn_pulse():
    """``u3(0, 0, pi/2)`` decomposes to an Rz and a zero-angle ``R``. The
    pass deletes the ``R`` rather than split it over the two phases q[0] and
    q[1] then carry."""

    @squin.kernel
    def main():
        q = squin.qalloc(3)
        squin.rz(0.6, q[0])
        squin.broadcast.u3(0.0, 0.0, math.pi / 2, ilist.IList([q[0], q[1]]))
        squin.broadcast.h(ilist.IList([q[0], q[1]]))
        return squin.broadcast.measure(q)

    mt = PhysicalPipeline().emit(main, no_raise=False)
    rotations = [
        _const(stmt.rotation_angle) % 1
        for stmt in _stmts(mt, (move.LocalR, move.GlobalR))
    ]
    assert rotations and 0 not in rotations


@squin.kernel(typeinfer=True, fold=True)
def _physical_fragment():
    q = squin.qalloc(4)
    squin.h(q[0])
    squin.t(q[0])
    squin.rz(0.3, q[1])
    squin.cx(q[0], q[1])
    squin.s(q[1])
    squin.h(q[2])
    squin.cx(q[1], q[3])
    squin.rx(0.7, q[3])
    squin.broadcast.h(q)
    squin.t(q[2])
    squin.cx(q[2], q[0])
    squin.broadcast.ry(0.4, q)


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"policy": DrainConflicts()}, {"flush_residual": True}],
    ids=["split", "drain", "flush_residual"],
)
def test_physical_program_is_unchanged_up_to_global_phase(kwargs):
    """Moves, CZs, T/S/Rz and non-uniform broadcast gates, with no terminal
    measurement so the residual is written back: the rewritten program must
    prepare exactly the original state. The phase follows each atom through
    the CZ moves, or this would fail."""
    arch_spec = get_physical_arch_spec()
    mt = squin_to_move(
        _physical_fragment,
        layout_heuristic=PhysicalLayoutHeuristicGraphPartitionCenterOut(),
        placement_strategy=PalindromePlacementStrategy(
            inner=PhysicalPlacementStrategy()
        ),
        logical_initialize=False,
        no_raise=False,
    )
    assert _stmts(mt, move.Move), "the check is only meaningful across moves"
    EliminateLocalRz(mt.dialects, arch_spec=arch_spec, no_raise=False, **kwargs)(mt)
    if not kwargs:
        # Only the residual write-back is left, after the last gate.
        order = {stmt: i for i, stmt in enumerate(mt.callable_region.blocks[0].stmts)}
        gates = _stmts(mt, (move.LocalR, move.GlobalR, move.CZ, move.Move))
        last_gate = max(order[stmt] for stmt in gates)
        assert _rz(mt) and all(order[rz] > last_gate for rz in _rz(mt))

    roundtrip = MoveToSquinPhysical(arch_spec).emit(mt, no_raise=False)
    assert _same_state(_statevector(_physical_fragment), _statevector(roundtrip))


def test_logical_pipeline_emits_no_rz_without_transversal_rewrite():
    @steane_kernel
    def main():
        reg = squin.qalloc(2)
        squin.s(reg[0])
        squin.h(reg[0])
        squin.cx(reg[0], reg[1])
        squin.h(reg[1])
        steane713.terminal_measure(reg)

    assert _no_rz(LogicalPipeline().emit(main, no_raise=False))


@steane_kernel
def _star_then_transversal():
    reg = squin.qalloc(1)
    squin.h(reg[0])
    extensions.star_rz(0.1, reg)
    squin.h(reg[0])
    squin.s(reg[0])
    squin.x(reg[0])


@pytest.mark.parametrize(
    "simulation",
    [True, False],
    # False keeps LogicalInitialize through the transversal rewrite, which the
    # analysis must pass through rather than treat as a barrier.
    ids=["physical-initialize", "logical-initialize"],
)
def test_logical_pipeline_absorbs_the_star_rz_into_a_split_transversal_gate(
    simulation: bool,
):
    @steane_kernel
    def main():
        reg = squin.qalloc(1)
        squin.h(reg[0])
        extensions.star_rz(0.1, reg)
        squin.h(reg[0])
        steane713.terminal_measure(reg)

    physical = LogicalPipeline(
        transversal_rewrite=True,
        simulation=simulation,
        placement_strategy=LogicalPlacementStrategyNoHome(),
    ).emit(main, no_raise=False)

    assert _no_rz(physical)
    # The STAR phase sits on 3 of the block's 7 atoms, so the second H's
    # rotation splits 4 + 3, and the 3 carry the symbolic STAR angle.
    shifted = [
        stmt
        for stmt in _stmts(physical, move.LocalR)
        if isinstance(stmt.axis_angle.owner, py.Sub)
    ]
    assert shifted
    for stmt in shifted:
        assert len(stmt.location_addresses) == 3
        invoke = stmt.axis_angle.owner.rhs.owner
        assert isinstance(invoke, func.Invoke) and invoke.callee is steane_star_theta


def test_logical_pipeline_keeps_a_transversal_x_after_star_as_one_pulse():
    """The STAR phase sits on 3 of the block's 7 atoms. A transversal X over
    all 7 only flips its sign, so of the gates here only the second H splits, 4 + 3."""

    @steane_kernel
    def main():
        reg = squin.qalloc(2)  # a second block, so that the gates stay local
        squin.h(reg[0])
        extensions.star_rz(0.1, ilist.IList([reg[0]]))
        squin.x(reg[0])
        squin.h(reg[0])
        steane713.terminal_measure(reg)

    physical = LogicalPipeline(
        transversal_rewrite=True,
        simulation=True,
        placement_strategy=LogicalPlacementStrategyNoHome(),
    ).emit(main, no_raise=False)

    assert _no_rz(physical)
    assert not _stmts(physical, move.GlobalR)
    assert [
        (abs(_const(stmt.rotation_angle)), len(stmt.location_addresses))
        for stmt in _stmts(physical, move.LocalR)
    ] == [(0.25, 7), (0.5, 7), (0.25, 4), (0.25, 3)]


def _logical_fragment_to_move(apply: bool) -> ir.Method:
    """LogicalPipeline's stages, without a terminal measurement.

    The pipeline insists on one; ``no_raise`` lets the native stage carry on
    without it, which is what makes a statevector comparison possible.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        place = LogicalNativeToPlace(
            arch_spec=get_logical_arch_spec(), transversal_rewrite=True
        ).emit(_star_then_transversal, no_raise=True)
    SequentialPlacePass(place.dialects)(place)
    mt = PlaceToMove(
        layout_heuristic=LogicalLayoutHeuristic(),
        placement_strategy=LogicalPlacementStrategyNoHome(),
        insert_initialize=True,
    ).emit(place)
    transversal_rewrites(mt)
    if apply:
        EliminateLocalRz(
            mt.dialects, arch_spec=get_physical_arch_spec(), no_raise=False
        )(mt)
    return mt


def test_star_program_is_unchanged_up_to_global_phase():
    """The STAR phase on part of a block, commuted through split transversal
    gates and written back at the end, must give back the same 7-atom state."""

    def statevector(mt: ir.Method) -> np.ndarray:
        squin_mt = MoveToSquinLogical(
            arch_spec=get_physical_arch_spec(),
            noise_model=generate_logical_noise_model(),
            add_noise=False,
            aggressive_unroll=True,
        ).emit(mt, no_raise=False)
        return _statevector(squin_mt)

    rewritten = _logical_fragment_to_move(apply=True)
    assert any(
        isinstance(stmt.axis_angle.owner, py.Sub)
        for stmt in _stmts(rewritten, move.LocalR)
    ), "the STAR phase should have been absorbed into a split gate"
    assert _same_state(
        statevector(_logical_fragment_to_move(apply=False)), statevector(rewritten)
    )
