"""Adversarial regression tests for ``EliminateLocalRz`` (issue #1105).

The contract under test is exactness: the rewritten move program must prepare
the original state up to a global phase whenever its state chain does not end
in a measurement (the residual frame is then written back). The oracle is the
statevector of ``MoveToSquinPhysical`` before and after the pass, which runs
every stateful statement in program order.

Hand-built programs run on the logical Gemini spec unless stated otherwise:
one site per word, words ``2k`` and ``2k + 1`` are CZ partners in zone 0.
"""

from __future__ import annotations

import random
import warnings
from collections.abc import Iterator

import bloqade.squin as squin
import numpy as np
import pytest
from bloqade.pyqrack.device import StackMemorySimulator
from kirin import ir, rewrite
from kirin.dialects import func, py

from bloqade.lanes.analysis.phase_frame import (
    DrainConflicts,
    FrameConflict,
    FrameConflictPolicy,
    Resolution,
)
from bloqade.lanes.arch.gemini.logical import get_arch_spec as get_logical_arch_spec
from bloqade.lanes.arch.gemini.physical import (
    get_arch_spec as get_physical_arch_spec,
)
from bloqade.lanes.arch.spec import ArchSpec
from bloqade.lanes.bytecode._native import (
    Grid as RustGrid,
    Mode as RustMode,
    SiteBus,
    WordBus,
    Zone as RustZone,
)
from bloqade.lanes.bytecode.word import Word
from bloqade.lanes.dialects import move, steane713
from bloqade.lanes.dialects.steane713 import extensions
from bloqade.lanes.heuristics.logical.layout import LogicalLayoutHeuristic
from bloqade.lanes.heuristics.logical.placement import LogicalPlacementStrategyNoHome
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.lanes.passes import SequentialPlacePass
from bloqade.lanes.prelude import kernel
from bloqade.lanes.rewrite.eliminate_local_rz import EliminateLocalRz
from bloqade.lanes.transform import (
    LogicalNativeToPlace,
    LogicalPipeline,
    MoveToSquinLogical,
    MoveToSquinPhysical,
    PlaceToMove,
)
from bloqade.lanes.transform.pipeline import transversal_rewrites
from bloqade.lanes.types import State

from ..validation._steane_kernel import kernel as steane_kernel

LOGICAL = get_logical_arch_spec()
Z = move.ZoneAddress(0)
A = move.LocationAddress(0, 0)
B = move.LocationAddress(2, 0)


# --- helpers -----------------------------------------------------------------


def _stmts(mt: ir.Method, kind) -> list:
    return [stmt for stmt in mt.callable_region.walk() if isinstance(stmt, kind)]


def _const(value: ir.SSAValue) -> float:
    owner = value.owner
    assert isinstance(owner, py.Constant), owner
    return float(owner.value.unwrap())


def _used_before_defined(mt: ir.Method) -> list[str]:
    """Operands read before the statement defining them, in a single block.

    ``ir.Method.verify`` does not check this, but cloning the method does
    (``Region.clone`` raises), and so does every interpreter that runs it.
    """
    (block,) = mt.callable_region.blocks
    defined: set[ir.SSAValue] = set(block.args)
    problems = []
    for stmt in block.stmts:
        problems += [
            f"{stmt.name} reads {arg.name or arg} before its definition"
            for arg in stmt.args
            if arg not in defined
        ]
        defined.update(stmt.results)
    return problems


def _statevector(mt: ir.Method, arch_spec: ArchSpec = LOGICAL) -> np.ndarray:
    squin_mt = MoveToSquinPhysical(arch_spec).emit(mt, no_raise=False)
    return np.asarray(StackMemorySimulator().state_vector(squin_mt))


def _same_state(a: np.ndarray, b: np.ndarray) -> bool:
    overlap = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return bool(abs(overlap - 1) < 1e-9)


def _assert_exact(
    original: ir.Method, rewritten: ir.Method, arch_spec: ArchSpec = LOGICAL
) -> None:
    assert not _used_before_defined(rewritten), _used_before_defined(rewritten)
    assert _same_state(
        _statevector(original, arch_spec), _statevector(rewritten, arch_spec)
    ), "the rewritten program prepares a different state"


def _rewrite(mt: ir.Method, arch_spec: ArchSpec = LOGICAL, **kwargs) -> ir.Method:
    """Run the pass on a copy of ``mt``; ``mt`` itself is left as written."""
    out = mt.similar()
    kwargs.setdefault("no_raise", False)
    EliminateLocalRz(out.dialects, arch_spec=arch_spec, **kwargs)(out)
    return out


# --- seeded random programs --------------------------------------------------
#
# Random sequences of LocalRz / GlobalRz / LocalR / GlobalR / CZ / single-lane
# Move / Store+Load on five atoms, ending without a measurement. Atoms start on
# words 0 and 1 (CZ partners) plus 2, 4, 6, and move along any lane whose
# destination is free, so CZ pairings change as the program runs. About a third
# of the local gates draw their sites from words 0 to 7 whether or not an atom is
# there, so some reach an empty site, and a few reach nothing else.

_WORDS = (0, 1, 2, 4, 6)
_LOCS = tuple(move.LocationAddress(word, 0) for word in _WORDS)
_SITES = tuple(move.LocationAddress(word, 0) for word in range(8))
_ENDPOINTS = {lane: LOGICAL.get_endpoints(lane) for lane in LOGICAL.iter_all_lanes()}
_ANGLES = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0, -0.25, 1.375)


@kernel
def _template():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=_LOCS)
    move.store(s1)


def _random_program(
    seed: int,
    steps: int = 20,
    symbolic: bool = False,
    half_turn: float | None = None,
) -> ir.Method:
    """A random straight-line move program, deterministic in ``seed``.

    With ``half_turn``, half the ``R`` gates rotate by that angle and the rest
    by less than half a turn, instead of by any angle.

    With ``symbolic``, about half the angles are ``py.Add`` of two literals:
    not a literal to ``constant_float``, so the pass carries them as symbols,
    but concrete for the simulator. They are defined at the top of the block,
    so wherever the pass emits arithmetic on them they are already in scope.
    """
    rng = random.Random(seed)
    mt = _template.similar()
    (block,) = mt.callable_region.blocks
    top = block.first_stmt
    assert top is not None
    fill = next(stmt for stmt in block.stmts if isinstance(stmt, move.Fill))
    tail_store = next(stmt for stmt in block.stmts if isinstance(stmt, move.Store))
    occupied = dict.fromkeys(_LOCS)
    state: ir.SSAValue = fill.result

    def angle() -> ir.SSAValue:
        value = (
            rng.choice(_ANGLES)
            if rng.random() < 0.5
            else round(rng.uniform(-1.5, 1.5), 3)
        )
        if symbolic and rng.random() < 0.5:
            split = round(rng.uniform(-0.5, 0.5), 3)
            (lhs := py.Constant(value - split)).insert_before(top)
            (rhs := py.Constant(split)).insert_before(top)
            (total := py.Add(lhs.result, rhs.result)).insert_before(top)
            return total.result
        (literal := py.Constant(value)).insert_before(tail_store)
        return literal.result

    def rotation() -> ir.SSAValue:
        if half_turn is None:
            return angle()
        other = round(rng.uniform(0.05, 0.45), 3)
        value = half_turn if rng.random() < 0.5 else other
        (literal := py.Constant(value)).insert_before(tail_store)
        return literal.result

    def sites() -> tuple[move.LocationAddress, ...]:
        locations = _SITES if rng.random() < 0.35 else tuple(occupied)
        return tuple(rng.sample(locations, rng.randint(1, len(locations))))

    def emit(stmt: ir.Statement) -> None:
        nonlocal state
        stmt.insert_before(tail_store)
        state = stmt.results[0]

    # Leave |0...0> first, or an Rz is only a phase and the check is vacuous.
    emit(move.GlobalR(state, angle(), angle()))
    ops = ["local_rz", "global_rz", "local_r", "global_r", "cz", "move", "reload"]
    for _ in range(steps):
        op = rng.choices(ops, weights=[25, 10, 20, 12, 10, 15, 8])[0]
        if op == "local_rz":
            emit(move.LocalRz(state, angle(), location_addresses=sites()))
        elif op == "global_rz":
            emit(move.GlobalRz(state, angle()))
        elif op == "local_r":
            emit(move.LocalR(state, angle(), rotation(), location_addresses=sites()))
        elif op == "global_r":
            emit(move.GlobalR(state, angle(), rotation()))
        elif op == "cz":
            emit(move.CZ(state, zone_address=Z))
        elif op == "move":
            lanes = [
                lane
                for lane, (src, dst) in _ENDPOINTS.items()
                if src in occupied and dst not in occupied and dst in _SITES
            ]
            if lanes:
                lane = rng.choice(lanes)
                src, dst = _ENDPOINTS[lane]
                emit(move.Move(state, lanes=(lane,)))
                del occupied[src]
                occupied[dst] = None
        else:
            move.Store(state).insert_before(tail_store)
            emit(move.Load())
    tail_store.args.set_item(0, state)
    return mt


class _MixedPolicy(FrameConflictPolicy):
    """Splits or drains depending on the conflict, deterministically, and
    records every conflict it is shown."""

    def __init__(self) -> None:
        self.seen: list[FrameConflict] = []

    def resolve(self, conflict: FrameConflict) -> Resolution:
        self.seen.append(conflict)
        words = sum(loc.word_id for group in conflict.groups for loc in group.locations)
        return Resolution.DRAIN if words % 2 else Resolution.SPLIT


_CONFIGS = {
    "split": {},
    "drain": {"policy": DrainConflicts()},
    "flush": {"flush_residual": True},
}


def _cases() -> Iterator:
    for seed in range(12):
        for config in _CONFIGS:
            yield pytest.param(seed, config, seed % 2 == 1, id=f"{seed}-{config}")


@pytest.mark.parametrize("seed, config, symbolic", list(_cases()))
def test_random_program_is_unchanged_up_to_global_phase(seed, config, symbolic):
    original = _random_program(seed, symbolic=symbolic)
    assert _stmts(original, (move.LocalRz, move.GlobalRz)), "nothing to eliminate"
    rewritten = _rewrite(original, **_CONFIGS[config])
    _assert_exact(original, rewritten)


@pytest.mark.parametrize("seed", range(12, 18))
def test_random_program_under_split_policy_keeps_only_the_tail_write_back(seed):
    """Under the default policy every Rz is gone except the residual written
    back after the last pulse, and no GlobalRz survives at all."""
    original = _random_program(seed, symbolic=seed % 2 == 0)
    rewritten = _rewrite(original)
    (block,) = rewritten.callable_region.blocks
    order = {stmt: i for i, stmt in enumerate(block.stmts)}
    pulses = _stmts(rewritten, (move.LocalR, move.GlobalR, move.CZ, move.Move))
    last_pulse = max(order[stmt] for stmt in pulses)
    assert not _stmts(rewritten, move.GlobalRz)
    assert all(order[rz] > last_pulse for rz in _stmts(rewritten, move.LocalRz))
    _assert_exact(original, rewritten)


@pytest.mark.parametrize("seed", range(18, 24))
def test_random_program_under_a_mixed_policy_is_exact(seed):
    """Split and drain in one program: a drain resets the drained atoms'
    frames, which every later split must then see."""
    policy = _MixedPolicy()
    original = _random_program(seed, steps=24, symbolic=seed % 2 == 0)
    rewritten = _rewrite(original, policy=policy)
    _assert_exact(original, rewritten)
    for conflict in policy.seen:
        phases = [group.phase for group in conflict.groups]
        assert len(phases) >= 2 and len(set(phases)) == len(phases)
        assert all(group.locations for group in conflict.groups)


def _pulses(mt: ir.Method) -> int:
    return len(_stmts(mt, (move.LocalR, move.GlobalR, move.LocalRz, move.GlobalRz)))


@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize("seed", range(24, 36))
def test_random_program_of_half_turns_is_exact_and_never_costs_a_pulse(seed, config):
    """Half turns reflect the frame rather than split or drain. The same
    program with every half turn a little short of one has no such rule, so
    its pulse count is what splitting or draining costs."""
    symbolic = seed % 2 == 1
    original = _random_program(seed, symbolic=symbolic, half_turn=0.5)
    rewritten = _rewrite(original, **_CONFIGS[config])
    _assert_exact(original, rewritten)

    resolved = _rewrite(
        _random_program(seed, symbolic=symbolic, half_turn=0.4999), **_CONFIGS[config]
    )
    assert _pulses(rewritten) <= _pulses(resolved)


@pytest.mark.parametrize(
    "seed, symbolic", [(3, False), (8, True)], ids=["literal", "symbolic"]
)
def test_second_run_on_a_fragment_leaves_the_same_program(seed, symbolic):
    """The residual write-back of the first run is absorbed by the second and
    written back again: the program must come out as it went in.

    With a symbolic residual, the first run's write-back reads arithmetic the
    first run emitted just after the tail; the second run deletes that
    ``LocalRz`` and writes its own residual back ahead of the arithmetic (the
    same ordering bug as
    ``test_residual_write_back_comes_after_its_angle_is_computed``)."""
    once = _rewrite(_random_program(seed, symbolic=symbolic))
    twice = _rewrite(once)

    def shape(mt: ir.Method) -> list:
        return [
            (type(stmt).__name__, getattr(stmt, "location_addresses", None))
            for stmt in _stmts(mt, move.StatefulStatement)
        ]

    assert shape(twice) == shape(once)
    _assert_exact(once, twice)


# --- the residual write-back -------------------------------------------------


@kernel
def _ends_on_a_computed_rz(theta: float):
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.0, 0.5, location_addresses=(A,))
    angle = theta * 2.0
    s3 = move.local_rz(s2, angle, location_addresses=(A,))
    move.store(s3)


def test_residual_write_back_comes_after_its_angle_is_computed():
    """A fragment whose last statement is an Rz by a computed angle.

    The Rz is deleted, so the open tail falls back to the ``LocalR`` before
    it, and the residual is inserted right after that ``LocalR`` -- ahead of
    ``theta * 2.0``, which it reads.
    """
    rewritten = _rewrite(_ends_on_a_computed_rz)

    (local_rz,) = _stmts(rewritten, move.LocalRz)
    assert local_rz.location_addresses == (A,)
    assert not _used_before_defined(rewritten), _used_before_defined(rewritten)


@steane_kernel
def _star_rz_last():
    reg = squin.qalloc(1)
    squin.h(reg[0])
    extensions.star_rz(0.1, reg)


def _transversal_fragment(main: ir.Method) -> ir.Method:
    """LogicalPipeline's stages up to ``EliminateLocalRz``, on a fragment.

    The pipeline insists on a terminal measurement; ``no_raise`` lets the
    native stage carry on without one, which is what makes a statevector
    comparison possible.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        place = LogicalNativeToPlace(arch_spec=LOGICAL, transversal_rewrite=True).emit(
            main, no_raise=True
        )
    SequentialPlacePass(place.dialects)(place)
    mt = PlaceToMove(
        layout_heuristic=LogicalLayoutHeuristic(),
        placement_strategy=LogicalPlacementStrategyNoHome(),
        insert_initialize=True,
    ).emit(place)
    transversal_rewrites(mt)
    return mt


def _physical_statevector(mt: ir.Method) -> np.ndarray:
    squin_mt = MoveToSquinLogical(
        arch_spec=get_physical_arch_spec(),
        noise_model=generate_logical_noise_model(),
        add_noise=False,
        aggressive_unroll=True,
    ).emit(mt, no_raise=False)
    return np.asarray(StackMemorySimulator().state_vector(squin_mt))


def test_fragment_ending_on_a_star_rz_is_unchanged_up_to_global_phase():
    """The same bug in the shape the pipelines produce: ``RewriteStarRz``
    computes the STAR angle with a ``func.Invoke`` just before the gadget's
    ``LocalRz``, so a fragment ending on ``star_rz`` writes its residual back
    ahead of that ``Invoke``. ``MoveToSquin`` then fails to clone the method.
    """
    original = _transversal_fragment(_star_rz_last)
    rewritten = _rewrite(original, arch_spec=get_physical_arch_spec())
    assert not _used_before_defined(rewritten), _used_before_defined(rewritten)
    assert _same_state(
        _physical_statevector(original), _physical_statevector(rewritten)
    )


@steane_kernel
def _two_blocks_with_star():
    reg = squin.qalloc(2)
    squin.h(reg[0])
    squin.h(reg[1])
    extensions.star_rz(0.1, reg[0:1])
    squin.s(reg[1])
    squin.cx(reg[0], reg[1])
    squin.h(reg[0])
    squin.h(reg[1])


@pytest.mark.parametrize(
    "kwargs", [{}, {"policy": DrainConflicts()}], ids=["split", "drain"]
)
def test_two_block_star_program_is_unchanged_up_to_global_phase(kwargs):
    """Two Steane blocks, 14 atoms: a STAR phase on 3 atoms of one block and
    transversal S on the other, carried through the block moves and the
    transversal CZ, then absorbed into split transversal gates."""
    original = _transversal_fragment(_two_blocks_with_star)
    assert _stmts(original, move.Move) and _stmts(original, move.CZ)
    rewritten = _rewrite(original, arch_spec=get_physical_arch_spec(), **kwargs)
    assert not _used_before_defined(rewritten)
    assert _same_state(
        _physical_statevector(original), _physical_statevector(rewritten)
    )


@steane_kernel
def _star_rz_then_measure():
    reg = squin.qalloc(1)
    squin.h(reg[0])
    extensions.star_rz(0.1, reg)
    steane713.terminal_measure(reg)


def test_a_dropped_star_phase_leaves_no_dead_angle_computation():
    """Nit. When the STAR phase is dropped at the measurement, the
    ``func.Invoke steane_star_theta`` that computed it has no use left, and
    ``maybe_pure=False`` keeps the pass's DCE from removing it, so the
    pipeline emits a dead call. Before the pass existed the gadget's
    ``LocalRz`` consumed it."""
    out = LogicalPipeline(
        transversal_rewrite=True, placement_strategy=LogicalPlacementStrategyNoHome()
    ).emit(_star_rz_then_measure, no_raise=False)

    assert not _stmts(out, (move.LocalRz, move.GlobalRz))
    dead = [
        stmt.callee.sym_name
        for stmt in _stmts(out, func.Invoke)
        if not any(result.uses for result in stmt.results)
    ]
    assert not dead, f"unused calls left behind: {dead}"


# --- where a Load resumes from ------------------------------------------------


def _two_zone_arch() -> ArchSpec:
    """Two words of two sites each, in two zones (as in
    ``tests/analysis/atom/test_measurement_positions.py``). The bundled specs
    have one zone, so a measurement there always reads every atom."""

    def zone(x_positions):
        return RustZone(
            name="z",
            grid=RustGrid.from_positions(x_positions, [0.0, 1.0]),
            site_buses=[SiteBus(src=[0], dst=[1])],
            word_buses=[WordBus(src=[0], dst=[1])],
            words_with_site_buses=[0, 1],
            sites_with_word_buses=[0],
            entangling_pairs=[(0, 1)],
        )

    return ArchSpec.from_components(
        words=(Word(sites=((0, 0), (1, 0))), Word(sites=((0, 1), (1, 1)))),
        zones=(zone([0.0, 10.0]), zone([100.0, 110.0])),
        modes=[RustMode(name="all", zones=[0, 1], bitstring_order=[])],
    )


TWO_ZONES = _two_zone_arch()
IN_ZONE_0 = move.LocationAddress(0, 0, 0)
IN_ZONE_1 = move.LocationAddress(0, 0, 1)


@kernel
def _rz_measure_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(IN_ZONE_0, IN_ZONE_1))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(IN_ZONE_1,))
    move.store(s2)
    s3 = move.local_rz(s2, 0.25, location_addresses=(IN_ZONE_1,))
    move.local_r(s3, 0.0, 0.0, location_addresses=(IN_ZONE_0,))  # -> Measure
    s5 = move.load()
    s6 = move.local_r(s5, 0.0, 0.5, location_addresses=(IN_ZONE_1,))
    move.store(s6)


def _measure_then_load() -> ir.Method:
    """Rz on the zone-1 atom, a mid-circuit ``move.Measure`` of zone 0 only,
    then a ``Load`` with no ``Store`` in between.

    ``AtomInterpreter`` sets the stored state at a ``Measure`` as it does at a
    ``Store``, so the ``Load`` resumes from the measured state. There is no
    ``move.measure`` wrapper, so the placeholder gate is swapped for one.
    """
    mt = _rz_measure_load.similar()
    placeholder = _stmts(mt, move.LocalR)[1]
    measure = move.Measure(placeholder.current_state, zone_addresses=(Z,))
    measure.insert_before(placeholder)
    placeholder.result.replace_by(measure.result)
    placeholder.delete()
    return mt


def test_a_load_after_a_measure_resumes_from_the_measured_frame():
    """The zone-1 atom is not measured, so its pending 0.25 must reach the
    ``LocalR`` after the ``Load``. The analysis's ``measure`` rule does not
    update ``stored`` (``AtomInterpreter.measure_impl`` does update
    ``current_state``), so the ``Load`` resumes from the frame stored before
    the Rz and the phase is lost."""
    original = _measure_then_load()
    # The zone-0 atom is never pulsed, so measuring it is deterministic, and
    # MoveToSquin ignores move.Measure: the statevector stays comparable.
    rewritten = _rewrite(original, arch_spec=TWO_ZONES)

    _assert_exact(original, rewritten, TWO_ZONES)
    last = _stmts(rewritten, move.LocalR)[-1]
    assert _const(last.axis_angle) == 0.75


@kernel
def _subroutine(state: State):
    s1 = move.local_r(state, 0.05, 0.15, location_addresses=(A,))
    move.store(s1)


@kernel
def _rz_then_subroutine():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    s3 = move.local_rz(s2, 0.2, location_addresses=(A,))
    move.store(s3)
    _subroutine(s3)
    s4 = move.load()
    s5 = move.local_r(s4, 0.3, 0.4, location_addresses=(A,))
    move.store(s5)


def _inlined(mt: ir.Method) -> ir.Method:
    out = mt.similar()
    rewrite.Walk(rewrite.Inline(heuristic=lambda _: True)).rewrite(out.code)
    assert not _stmts(out, func.Invoke)
    return out


def test_a_load_after_a_barrier_does_not_reapply_the_drained_frame():
    """``func.Invoke`` of a kernel that takes the state is a barrier: under
    ``no_raise`` the pending 0.2 is drained as ``LocalRz`` just before it,
    and the frame after it is empty. The ``Load`` after the call resumes from
    ``stored``, which the barrier never cleared -- so the drained 0.2 is
    absorbed into the next ``LocalR`` and written back at the end a second
    time. No warning is raised either way."""
    original = _rz_then_subroutine
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # not skipped: the barrier is drained
        rewritten = _rewrite(original, no_raise=True)

    _assert_exact(_inlined(original), _inlined(rewritten))
    (invoke,) = _stmts(rewritten, func.Invoke)
    drained = invoke.args[0].owner
    assert isinstance(drained, move.LocalRz) and _const(drained.rotation_angle) == 0.2
    last = _stmts(rewritten, move.LocalR)[-1]
    assert _const(last.axis_angle) == pytest.approx(0.3)  # nothing pending


# --- state chains that fork or dead-end -----------------------------------------


@kernel
def _rz_on_a_dead_end():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    move.store(s2)
    move.local_rz(s2, 0.2, location_addresses=(A,))  # result never threaded on
    s4 = move.load()
    s5 = move.local_r(s4, 0.3, 0.4, location_addresses=(A,))
    move.store(s5)


@kernel
def _rz_on_a_fork():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    move.local_rz(s2, 0.2, location_addresses=(A,))
    s4 = move.local_r(s2, 0.3, 0.4, location_addresses=(A,))  # forks from s2
    move.store(s4)


@pytest.mark.parametrize(
    "program", [_rz_on_a_dead_end, _rz_on_a_fork], ids=["dead-end", "fork"]
)
def test_a_non_linear_state_chain_is_rewritten_exactly_or_left_alone(program):
    """Frames follow ``State`` SSA values, but the hardware -- and
    ``MoveToSquin`` -- runs every statement in program order. An Rz whose
    result no later statement consumes still pulses the atom; the pass
    deletes it and attributes its phase to nothing. Refusing the program
    (warning and leaving it as written) would satisfy this test too."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rewritten = _rewrite(program, no_raise=True)
    _assert_exact(program, rewritten)


# --- statements the frame passes through or stops at ---------------------------


@kernel
def _initialize_one_atom_while_another_carries_a_frame():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A, B))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(B,))
    s3 = move.local_rz(s2, 0.3, location_addresses=(B,))
    s4 = move.logical_initialize(
        s3, thetas=(0.2,), phis=(0.1,), lams=(0.4,), location_addresses=(A,)
    )
    s5 = move.local_r(s4, 0.2, 0.35, location_addresses=(A, B))
    move.store(s5)


def test_initialize_passes_a_frame_on_other_atoms_through():
    """B's frame is not a barrier for an initialize of A: it is carried past
    and splits the final ``LocalR``, and only the write-back of B's 0.3
    remains, after it."""
    rewritten = _rewrite(_initialize_one_atom_while_another_carries_a_frame)

    unshifted, shifted = _stmts(rewritten, move.LocalR)[-2:]
    assert (unshifted.location_addresses, _const(unshifted.axis_angle)) == ((A,), 0.2)
    assert shifted.location_addresses == (B,)
    assert _const(shifted.axis_angle) == pytest.approx(0.9)  # 0.2 - 0.3 mod 1
    (residual,) = _stmts(rewritten, move.LocalRz)
    assert residual.current_state is shifted.result
    _assert_exact(_initialize_one_atom_while_another_carries_a_frame, rewritten)


@kernel
def _initialize_a_phased_atom():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A, B))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A, B))
    s3 = move.local_rz(s2, 0.3, location_addresses=(A,))
    s4 = move.local_rz(s3, 0.15, location_addresses=(B,))
    s5 = move.logical_initialize(
        s4, thetas=(0.2,), phis=(0.1,), lams=(0.4,), location_addresses=(A,)
    )
    s6 = move.local_r(s5, 0.2, 0.35, location_addresses=(A, B))
    move.store(s6)


def test_initialize_with_a_pending_frame_drains_exactly_under_no_raise():
    """The barrier drains the whole frame, including B's, which the
    initialize does not touch."""
    rewritten = _rewrite(_initialize_a_phased_atom, no_raise=True)
    (init,) = _stmts(rewritten, move.LogicalInitialize)
    last = _stmts(rewritten, move.LocalR)[-1]
    assert _const(last.axis_angle) == pytest.approx(0.2)  # nothing left to absorb
    assert isinstance(init.current_state.owner, move.LocalRz)
    _assert_exact(_initialize_a_phased_atom, rewritten)


@kernel
def _star_rz_between():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A, B))
    s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
    s3 = move.star_rz(s2, 0.1, location_addresses=(A, B), qubit_indices=(4, 5, 6))
    s4 = move.local_r(s3, 0.0, 0.5, location_addresses=(A,))
    future = move.end_measure(s4, zone_addresses=(Z,))
    return move.get_future_result(future, zone_address=Z, location_address=A)


def test_star_rz_is_kept_and_the_frame_passes_through_it():
    rewritten = _rewrite(_star_rz_between)

    assert not _stmts(rewritten, (move.LocalRz, move.GlobalRz))
    (star,) = _stmts(rewritten, move.StarRz)
    assert _const(star.rotation_angle) == 0.1
    (local_r,) = _stmts(rewritten, move.LocalR)
    assert _const(local_r.axis_angle) == 0.75
    assert local_r.current_state is star.result


@kernel
def _star_r_with_disagreeing_blocks():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A, B))
    s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
    s3 = move.star_r(s2, 0.1, 0.2, location_addresses=(A, B), qubit_indices=(0, 1, 5))
    future = move.end_measure(s3, zone_addresses=(Z,))
    return move.get_future_result(future, zone_address=Z, location_address=A)


def test_logical_star_r_splits_per_block_and_keeps_its_support():
    rewritten = _rewrite(_star_r_with_disagreeing_blocks)

    assert not _stmts(rewritten, move.LocalR), "a StarR must stay a StarR"
    shifted, unshifted = _stmts(rewritten, move.StarR)
    assert shifted.location_addresses == (A,)
    assert unshifted.location_addresses == (B,)
    assert _const(shifted.axis_angle) == pytest.approx(0.85)
    assert _const(unshifted.axis_angle) == pytest.approx(0.1)
    assert shifted.qubit_indices == unshifted.qubit_indices == (0, 1, 5)
    assert shifted.rotation_angle is unshifted.rotation_angle
    assert _const(shifted.rotation_angle) == 0.2
    assert unshifted.current_state is shifted.result


# --- round two: calls that take the state ----------------------------------------
#
# A ``func.Invoke`` that takes the state is a barrier: under ``no_raise`` the
# whole frame is drained as ``LocalRz`` just before it. The drain makes the
# pending phases real, but it does not change the frame the analysis keeps on
# the call's *input* state, nor does ``_open_tail`` see the call: it only looks
# for statements with the ``EmitsState`` trait, which ``func.Invoke`` lacks.
# Every program below is run under ``no_raise=True`` (the pipelines' default)
# and compared, inlined, against the original. Refusing a program (a warning
# and the program left as written) satisfies these tests too.


@kernel
def _returns_the_state(state: State) -> State:
    return move.local_r(state, 0.05, 0.15, location_addresses=(A,))


@kernel
def _ends_on_a_call():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    s3 = move.local_rz(s2, 0.2, location_addresses=(A,))
    _subroutine(s3)


@kernel
def _continues_from_a_call():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    s3 = move.local_rz(s2, 0.2, location_addresses=(A,))
    s4 = _returns_the_state(s3)
    move.store(s4)


@pytest.mark.parametrize(
    "program",
    [_ends_on_a_call, _continues_from_a_call],
    ids=["ends-on-the-call", "call-returns-the-state"],
)
def test_a_linear_chain_through_a_call_is_unchanged_up_to_global_phase(program):
    """Both chains are linear, so ``_check_linear`` accepts them. The 0.2 is
    drained before the call, as it should be. But the residual is computed
    from the frame on ``s3``, the last ``EmitsState`` result, which still
    holds the 0.2; and once the Rz is deleted the tail ``_open_tail`` finds
    again is the drain's own ``LocalRz``, so the residual goes in right after
    it: ``Rz(0.2) Rz(0.2) call``. The true tail is past the call, with nothing
    pending (or, with ``call-returns-the-state``, the call's result, whose
    frame the barrier leaves empty)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rewritten = _rewrite(program, no_raise=True)
    _assert_exact(_inlined(program), _inlined(rewritten))


@kernel
def _gate_on_a_state_a_call_took():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    s3 = move.local_rz(s2, 0.2, location_addresses=(A,))
    _subroutine(s3)
    s4 = move.local_r(s3, 0.3, 0.4, location_addresses=(A,))
    move.store(s4)


@kernel
def _store_and_load_a_state_a_call_took():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    s3 = move.local_rz(s2, 0.2, location_addresses=(A,))
    _subroutine(s3)
    move.store(s3)
    s4 = move.load()
    s5 = move.local_r(s4, 0.3, 0.4, location_addresses=(A,))
    move.store(s5)


@pytest.mark.parametrize(
    "program",
    [_gate_on_a_state_a_call_took, _store_and_load_a_state_a_call_took],
    ids=["gate-after-the-call", "store-and-load-after-the-call"],
)
def test_a_state_a_call_took_is_rewritten_exactly_or_left_alone(program):
    """``_check_linear`` accepts these: a statement that takes the latest
    state but makes none -- the call -- leaves ``latest`` where it was, so
    the gate on ``s3`` after the call (or a ``Store`` of ``s3`` and a
    ``Load``) passes as linear. The hardware runs the call first. The drain
    before the call applies the 0.2, then the next ``LocalR`` absorbs the 0.2
    still recorded on ``s3`` (directly, or through ``stored``) and the
    residual writes it back a second time. Refusing the program is the
    natural fix: a statement that consumes the state without producing one
    should end the chain, as ``EndMeasure`` does."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rewritten = _rewrite(program, no_raise=True)
    _assert_exact(_inlined(program), _inlined(rewritten))


# --- round two: where the residual write-back goes ------------------------------


@kernel
def _store_before_a_computed_rz(theta: float):
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    move.store(s2)
    angle = theta * 2.0
    s3 = move.local_rz(s2, angle, location_addresses=(A,))
    move.store(s3)


@kernel
def _call_store_before_a_computed_rz():
    _store_before_a_computed_rz(0.17)


@kernel
def _returns_a_computed_rz(theta: float) -> State:
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    angle = theta * 2.0
    return move.local_rz(s2, angle, location_addresses=(A,))


@kernel
def _call_returns_a_computed_rz():
    state = _returns_a_computed_rz(0.17)
    move.store(state)


def _called_with(caller: ir.Method, callee: ir.Method) -> ir.Method:
    """``caller``, with its one call redirected to ``callee``, inlined."""
    out = caller.similar()
    (invoke,) = _stmts(out, func.Invoke)
    invoke.callee = callee
    assert invoke.callee is callee
    return _inlined(out)


def test_a_store_between_the_tail_and_the_residual_angle_is_left_on_the_tail():
    """The Rz reads an angle computed after a ``Store`` of the tail ``s2``.
    The residual goes after the angle, so that ``Store`` sits between the
    tail and the anchor: it must keep reading ``s2`` (rewiring it would read
    the residual before it is defined), and with the repeated ``Store``
    deleted there is no use after the anchor at all."""
    rewritten = _rewrite(_store_before_a_computed_rz)

    assert not _used_before_defined(rewritten), _used_before_defined(rewritten)
    (residual,) = _stmts(rewritten, move.LocalRz)
    (store,) = _stmts(rewritten, move.Store)
    assert store.current_state is residual.current_state
    caller = _call_store_before_a_computed_rz
    assert _same_state(
        _statevector(_called_with(caller, _store_before_a_computed_rz)),
        _statevector(_called_with(caller, rewritten)),
    )


def test_a_returned_state_sees_the_residual():
    """The tail's only use after the anchor is the ``func.return``: it must
    return the state with the residual applied, or a caller tracking frames
    across the call would see a different state than the one the hardware
    reached."""
    rewritten = _rewrite(_returns_a_computed_rz)

    assert not _used_before_defined(rewritten), _used_before_defined(rewritten)
    (residual,) = _stmts(rewritten, move.LocalRz)
    (ret,) = _stmts(rewritten, func.Return)
    assert ret.value is residual.result
    caller = _call_returns_a_computed_rz
    assert _same_state(
        _statevector(_called_with(caller, _returns_a_computed_rz)),
        _statevector(_called_with(caller, rewritten)),
    )


# --- round two: a Load after a Measure under flush_residual ----------------------


@kernel
def _rz_store_measure_load_two_zones():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(IN_ZONE_0, IN_ZONE_1))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(IN_ZONE_1,))
    s3 = move.local_rz(s2, 0.25, location_addresses=(IN_ZONE_1,))
    move.store(s3)
    move.local_r(s3, 0.0, 0.0, location_addresses=(IN_ZONE_0,))  # -> Measure
    s5 = move.load()
    s6 = move.local_r(s5, 0.0, 0.5, location_addresses=(IN_ZONE_1,))
    move.store(s6)


def test_a_load_after_a_flushed_measure_resumes_from_an_empty_frame():
    """Under ``flush_residual`` the whole frame -- the unmeasured zone-1
    atom's 0.25 included -- is drained before the ``Measure``. The ``Store``
    before it holds 0.25, so a ``Load`` that resumed from that ``Store``
    rather than from the measured state would apply the 0.25 twice."""
    mt = _rz_store_measure_load_two_zones.similar()
    placeholder = _stmts(mt, move.LocalR)[1]
    measure = move.Measure(placeholder.current_state, zone_addresses=(Z,))
    measure.insert_before(placeholder)
    placeholder.result.replace_by(measure.result)
    placeholder.delete()

    rewritten = _rewrite(mt, arch_spec=TWO_ZONES, flush_residual=True)

    _assert_exact(mt, rewritten, TWO_ZONES)
    last = _stmts(rewritten, move.LocalR)[-1]
    assert _const(last.axis_angle) == 0.0  # nothing pending past the drain


# --- round three: a Load past a call that took the state --------------------------
#
# A call that takes the state and returns none ends the chain, and a ``Load``
# may resume after it: nothing is pending, since the barrier drained it. But
# the atom analysis does not see a ``Store`` inside the callee, so the
# ``Load`` resumes the atoms of the caller's last ``Store``. When the atom has
# moved since -- after that ``Store`` in the caller, or inside the callee --
# the analysis thinks the atom's new site is empty, deletes the Rz there as a
# no-op, and the phase is lost.

_LANE_FROM_A, (_, MOVED) = next(
    (lane, ends) for lane, ends in _ENDPOINTS.items() if ends[0] == A
)


@kernel
def _gate_at_the_moved_site(state: State):
    s1 = move.local_r(state, 0.05, 0.15, location_addresses=(MOVED,))
    move.store(s1)


@kernel
def _move_then_call_then_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    move.store(s1)
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    s3 = move.move(s2, lanes=(_LANE_FROM_A,))
    _gate_at_the_moved_site(s3)
    s4 = move.load()
    s5 = move.local_rz(s4, 0.3, location_addresses=(MOVED,))
    s6 = move.local_r(s5, 0.3, 0.4, location_addresses=(MOVED,))
    move.store(s6)


@kernel
def _move_and_store(state: State):
    s1 = move.move(state, lanes=(_LANE_FROM_A,))
    move.store(s1)


@kernel
def _callee_moves_then_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    move.store(s2)
    _move_and_store(s2)
    s4 = move.load()
    s5 = move.local_rz(s4, 0.3, location_addresses=(MOVED,))
    s6 = move.local_r(s5, 0.3, 0.4, location_addresses=(MOVED,))
    move.store(s6)


@kernel
def _move_and_return(state: State) -> State:
    return move.move(state, lanes=(_LANE_FROM_A,))


@kernel
def _void_call_on_a_returned_state_then_load():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.3, location_addresses=(A,))
    move.store(s2)
    s3 = _move_and_return(s2)
    _subroutine(s3)
    s4 = move.load()
    s5 = move.local_rz(s4, 0.3, location_addresses=(MOVED,))
    s6 = move.local_r(s5, 0.3, 0.4, location_addresses=(MOVED,))
    move.store(s6)


@pytest.mark.parametrize(
    "program",
    [
        _move_then_call_then_load,
        _callee_moves_then_load,
        _void_call_on_a_returned_state_then_load,
    ],
    ids=[
        "moved-before-the-call",
        "moved-inside-the-call",
        "void-call-on-an-untracked-state",
    ],
)
def test_a_load_past_a_call_keeps_an_rz_on_the_moved_atom(program):
    """``moved-before-the-call`` is accepted only since round three (no
    ``Store`` of the latest state before the call). ``moved-inside-the-call``
    was accepted before too. Either way the ``Load``'s atoms are unknown to
    the pass, so it must leave the statements after it as written (an
    untracked frame) or refuse the program.

    ``void-call-on-an-untracked-state`` (round four): the atom analysis gives
    a call's State result no atoms, so ``s3`` is untracked and the void call
    on it takes the ``untracked()`` path, not the barrier branch that now
    sets ``stored`` untracked. ``stored`` keeps the empty frame the first
    call's barrier left, so the ``Load`` resumes *tracked*, on the atoms of
    ``store(s2)`` -- still at A -- and the Rz at the moved site is deleted."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rewritten = _rewrite(program, no_raise=True)
    _assert_exact(_inlined(program), _inlined(rewritten))


# --- round five: a program that resumes atoms it never filled ---------------------


@kernel
def _resumes_the_callers_atoms():
    s0 = move.load()
    s1 = move.local_rz(s0, 0.3, location_addresses=(A,))
    s2 = move.local_r(s1, 0.1, 0.2, location_addresses=(A,))
    move.store(s2)


@kernel
def _fills_then_calls():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.0, 0.25, location_addresses=(A,))
    move.store(s2)
    _resumes_the_callers_atoms()


def test_a_program_that_resumes_atoms_it_never_filled_keeps_its_rz():
    """The other tracked ``stored`` a ``Load`` can resume: the entry value.

    A kernel whose first ``Load`` gates the state without a ``Fill`` resumes
    its caller's atoms -- the ``Load`` form of a ``State`` parameter, which
    the pass refuses. The atom analysis starts from an empty machine, so the
    Rz at A is deleted as a no-op on an empty site and the ``LocalR`` is left
    unshifted. Called from a kernel that filled A, the phase is lost. Not
    reachable from the pipelines, whose programs fill first. Refusing the
    program (or leaving it untracked until a ``Fill``) satisfies this test."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rewritten = _rewrite(_resumes_the_callers_atoms, no_raise=True)
    assert _same_state(
        _statevector(_called_with(_fills_then_calls, _resumes_the_callers_atoms)),
        _statevector(_called_with(_fills_then_calls, rewritten)),
    )


# --- R gates by a whole number of turns --------------------------------------


def _whole_turns(mt: ir.Method) -> list:
    """``R`` gates whose literal rotation is a whole number of turns."""
    return [
        stmt
        for stmt in _stmts(mt, (move.LocalR, move.GlobalR))
        if isinstance(stmt.rotation_angle.owner, py.Constant)
        and _const(stmt.rotation_angle) % 1 == 0
    ]


def _whole_turn_between_conflicting_frames(turns: float, gate: str) -> ir.Method:
    """A whole-turn ``R`` on two atoms whose phases disagree, then one that
    is not a whole turn on the same two atoms."""
    if gate == "local":

        @kernel
        def main():
            s0 = move.load()
            s1 = move.fill(s0, location_addresses=(A, B))
            s2 = move.local_r(s1, 0.0, 0.25, location_addresses=(A, B))
            s3 = move.local_rz(s2, 0.125, location_addresses=(B,))
            s4 = move.local_r(s3, 0.3, turns, location_addresses=(A, B))
            s5 = move.local_r(s4, 0.0, 0.25, location_addresses=(A, B))
            move.store(s5)

    else:

        @kernel
        def main():
            s0 = move.load()
            s1 = move.fill(s0, location_addresses=(A, B))
            s2 = move.local_r(s1, 0.0, 0.25, location_addresses=(A, B))
            s3 = move.local_rz(s2, 0.125, location_addresses=(B,))
            s4 = move.global_r(s3, 0.3, turns)
            s5 = move.local_r(s4, 0.0, 0.25, location_addresses=(A, B))
            move.store(s5)

    return main


@pytest.mark.parametrize("gate", ["local", "global"])
@pytest.mark.parametrize("turns", [0.0, 1.0, -2.0])
def test_a_whole_turn_r_is_deleted_and_the_frame_passes_through(turns, gate):
    """``R(phi, n)`` is ``(-1)**n`` on each atom it touches for any axis, so
    the pass deletes it instead of splitting it over the two phases. The frame
    reaches the next ``R`` unchanged, which is the only conflict the policy
    sees."""
    original = _whole_turn_between_conflicting_frames(turns, gate)
    policy = _MixedPolicy()
    rewritten = _rewrite(original, policy=policy)

    assert len(_whole_turns(original)) == 1
    assert not _whole_turns(rewritten)
    assert len(policy.seen) == 1
    _assert_exact(original, rewritten)


def test_a_whole_turn_star_r_is_kept():
    """A ``StarR`` angle is logical: the pulses the transversal rewrite makes
    of it need not be whole turns, so it is not deleted."""

    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A,))
        s2 = move.star_r(s1, 0.0, 1.0, location_addresses=(A,), qubit_indices=(0, 2, 4))
        move.store(s2)

    rewritten = _rewrite(main)
    assert len(_stmts(rewritten, move.StarR)) == 1


@kernel
def _r_by_an_unknown_angle(theta: float):
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s2 = move.local_r(s1, 0.0, theta, location_addresses=(A,))
    move.store(s2)


def test_an_r_by_an_unknown_angle_is_kept():
    rewritten = _rewrite(_r_by_an_unknown_angle)
    assert len(_stmts(rewritten, move.LocalR)) == 1


# --- half-turn R gates -------------------------------------------------------


def _half_turn_over_two_phases(turns: float, gate: str) -> ir.Method:
    """A half turn on ``A`` (1/8 pending) and ``B`` (nothing), then a gate on
    each that shows the phase it carries afterwards."""
    if gate == "local":

        @kernel
        def main():
            s0 = move.load()
            s1 = move.fill(s0, location_addresses=(A, B))
            s2 = move.local_r(s1, 0.0, 0.25, location_addresses=(A, B))
            s3 = move.local_rz(s2, 0.125, location_addresses=(A,))
            s4 = move.local_r(s3, 0.3, turns, location_addresses=(A, B))
            s5 = move.local_r(s4, 0.0, 0.2, location_addresses=(A,))
            s6 = move.local_r(s5, 0.0, 0.2, location_addresses=(B,))
            move.store(s6)

    else:

        @kernel
        def main():
            s0 = move.load()
            s1 = move.fill(s0, location_addresses=(A, B))
            s2 = move.local_r(s1, 0.0, 0.25, location_addresses=(A, B))
            s3 = move.local_rz(s2, 0.125, location_addresses=(A,))
            s4 = move.global_r(s3, 0.3, turns)
            s5 = move.local_r(s4, 0.0, 0.2, location_addresses=(A,))
            s6 = move.local_r(s5, 0.0, 0.2, location_addresses=(B,))
            move.store(s6)

    return main


@pytest.mark.parametrize("config", ["split", "drain"])
@pytest.mark.parametrize("gate", ["local", "global"])
@pytest.mark.parametrize("turns", [0.5, -0.5, 1.5])
def test_a_half_turn_over_two_phases_stays_one_pulse(turns, gate, config):
    """``R(phi, 1/2)`` turns a pending ``alpha`` into ``-alpha``, so it runs as
    written whatever phases its atoms carry, under either policy."""
    original = _half_turn_over_two_phases(turns, gate)
    rewritten = _rewrite(original, **_CONFIGS[config])

    _, half_turn, on_a, on_b = _stmts(rewritten, (move.LocalR, move.GlobalR))
    assert type(half_turn) is (move.LocalR if gate == "local" else move.GlobalR)
    assert _const(half_turn.axis_angle) == 0.3
    assert _const(half_turn.rotation_angle) == turns
    assert _const(on_a.axis_angle) == 0.125  # 0 - (-1/8)
    assert _const(on_b.axis_angle) == 0.0
    # Only the residual is written back, after the last gate.
    (residual,) = _stmts(rewritten, move.LocalRz)
    assert residual.location_addresses == (A,)
    assert _const(residual.rotation_angle) == 0.875
    _assert_exact(original, rewritten)


@pytest.mark.parametrize("turns", [0.25, 0.499, 0.75])
def test_an_r_that_is_not_a_half_turn_still_splits(turns):
    original = _half_turn_over_two_phases(turns, "local")
    rewritten = _rewrite(original)
    assert len(_stmts(rewritten, move.LocalR)) == 5
    _assert_exact(original, rewritten)


def test_a_half_turn_star_r_still_splits():
    """A ``StarR`` angle is logical, so the pulses the transversal rewrite makes
    of it need not be half turns."""

    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A, B))
        s2 = move.local_rz(s1, 0.25, location_addresses=(A,))
        s3 = move.star_r(
            s2, 0.1, 0.5, location_addresses=(A, B), qubit_indices=(0, 1, 5)
        )
        move.store(s3)

    assert len(_stmts(_rewrite(main), move.StarR)) == 2


C = move.LocationAddress(4, 0)
D = move.LocationAddress(6, 0)


@kernel
def _half_turn_over_a_shared_phase():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A, B, C, D))
    s2 = move.global_r(s1, 0.0, 0.25)
    s3 = move.local_rz(s2, 0.125, location_addresses=(A, B, C))
    s4 = move.local_r(s3, 0.0, 0.5, location_addresses=(A, B, D))
    s5 = move.global_r(s4, 0.0, 0.25)
    move.store(s5)


def test_a_half_turn_keeps_the_phase_most_atoms_agree_on():
    """Leaving the axis alone would leave A and B at -1/8, C at 1/8 and D at 0:
    three phases for the next gate to split over. Shifting it by 1/8 keeps C in
    step with A and B, for two."""
    rewritten = _rewrite(_half_turn_over_a_shared_phase)

    (half_turn,) = [
        stmt
        for stmt in _stmts(rewritten, move.LocalR)
        if _const(stmt.rotation_angle) == 0.5
    ]
    assert _const(half_turn.axis_angle) == 0.875
    after = [
        (stmt.location_addresses, _const(stmt.axis_angle))
        for stmt in _stmts(rewritten, move.LocalR)
        if _const(stmt.rotation_angle) == 0.25
    ]
    assert after == [((A, B, C), 0.875), ((D,), 0.75)]
    _assert_exact(_half_turn_over_a_shared_phase, rewritten)


@kernel
def _half_turn_that_breaks_up_later_gates():
    s = move.fill(move.load(), location_addresses=(A, B, C, D))
    s = move.global_r(s, 0.0, 0.25)
    s = move.local_rz(s, 0.125, location_addresses=(B, C))
    s = move.local_r(s, 0.0, 0.5, location_addresses=(A, B))
    s = move.local_r(s, 0.1, 0.2, location_addresses=(A, D))
    s = move.local_r(s, 0.1, 0.2, location_addresses=(B, C))
    s = move.local_r(s, 0.2, 0.2, location_addresses=(A, D))
    s = move.local_r(s, 0.2, 0.2, location_addresses=(B, C))
    move.store(s)


def test_a_half_turn_splits_when_one_pulse_would_cost_more_later():
    """A and D agree, and so do B and C, until the half turn on A and B. One
    pulse there changes A's phase or B's, and both later gates on that pair
    would split. Splitting the half turn costs one extra pulse, not two."""
    rewritten = _rewrite(_half_turn_that_breaks_up_later_gates)

    rotations = _stmts(rewritten, (move.LocalR, move.GlobalR))
    assert len(rotations) == 7
    assert [
        stmt.location_addresses
        for stmt in rotations
        if _const(stmt.rotation_angle) == 0.5
    ] == [(A,), (B,)]
    _assert_exact(_half_turn_that_breaks_up_later_gates, rewritten)


@kernel
def _half_turns_over_symbolic_phases(theta: float, phi: float):
    s = move.fill(move.load(), location_addresses=(A, B))
    s = move.global_r(s, 0.0, 0.25)
    s = move.local_rz(s, theta, location_addresses=(A,))
    s = move.local_rz(s, phi, location_addresses=(B,))
    s = move.global_r(s, 0.0, 0.5)
    s = move.local_r(s, 0.0, 0.2, location_addresses=(A,))
    move.store(s)


def test_a_half_turn_only_negates_a_symbolic_phase():
    """Shifting the axis by ``theta`` would leave ``2 * theta - phi`` on B, and a
    chain of half turns would double the multiplier each time, along with the
    rounding error of the angle it multiplies. So the axis only ever moves by a
    constant."""
    rewritten = _rewrite(_half_turns_over_symbolic_phases)

    _, half_turn = _stmts(rewritten, move.GlobalR)
    assert _const(half_turn.axis_angle) == 0.0
    multipliers = [_const(stmt.lhs) for stmt in _stmts(rewritten, py.Mult)]
    assert multipliers and set(multipliers) == {-1.0}


@kernel
def _symbolic_phase_undone_by_a_half_turn(theta: float):
    s = move.fill(move.load(), location_addresses=(A, B))
    s = move.global_r(s, 0.0, 0.25)
    s = move.local_rz(s, theta, location_addresses=(A,))
    s = move.global_r(s, 0.0, 0.5)
    s = move.local_rz(s, theta, location_addresses=(A,))
    s = move.global_r(s, 0.0, 0.25)
    move.store(s)


def test_a_symbolic_phase_that_cancels_leaves_no_frame():
    """The half turn leaves ``-theta`` on A and the second Rz brings it to zero,
    so the last gate has nothing to split over and nothing is left to write
    back."""
    rewritten = _rewrite(_symbolic_phase_undone_by_a_half_turn)

    assert len(_stmts(rewritten, move.GlobalR)) == 3
    assert not _stmts(rewritten, (move.LocalR, move.LocalRz))


# --- R gates that reach an empty site ----------------------------------------

EMPTY = move.LocationAddress(4, 0)


def _r_reaching_an_empty_site(phased: move.LocationAddress) -> ir.Method:
    @kernel
    def main():
        s0 = move.load()
        s1 = move.fill(s0, location_addresses=(A, B))
        s2 = move.local_r(s1, 0.0, 0.25, location_addresses=(A, B))
        s3 = move.local_rz(s2, 0.125, location_addresses=(phased,))
        s4 = move.local_r(s3, 0.0, 0.25, location_addresses=(EMPTY, A, B))
        move.store(s4)

    return main


@pytest.mark.parametrize("config", ["split", "drain"])
@pytest.mark.parametrize("phased", [A, B], ids=["first-site", "last-site"])
def test_an_r_reaching_an_empty_site_is_rewritten_exactly(phased, config):
    """An empty site joins the first group of a split, and a pulse there does
    nothing. The lowering used to drop a local gate with any empty site,
    which made the original gate a no-op and its split a real gate. A drain
    must not address the empty site either: there is no phase there."""
    original = _r_reaching_an_empty_site(phased)
    rewritten = _rewrite(original, **_CONFIGS[config])

    _assert_exact(original, rewritten)
    assert all(
        EMPTY not in rz.location_addresses for rz in _stmts(rewritten, move.LocalRz)
    )


# --- Store cleanup -----------------------------------------------------------


@kernel
def _stores_the_input_then_the_rz():
    s0 = move.load()
    s1 = move.fill(s0, location_addresses=(A,))
    s1 = move.local_r(s1, 0.0, 0.25, location_addresses=(A,))
    s2 = move.local_rz(s1, 0.125, location_addresses=(A,))
    move.store(s1)
    move.store(s2)
    s3 = move.local_r(move.load(), 0.0, 0.25, location_addresses=(A,))
    move.store(s3)


def test_a_store_of_the_rz_after_one_of_its_input_goes_exactly():
    """Once the Rz is gone, ``s2`` is ``s1``, so ``Store(s2)`` repeats the
    ``Store(s1)`` before it and is deleted. The ``Load`` still resumes the
    frame after the Rz: frames come from the analysis of the original program,
    where ``Store(s2)`` was last, and the ``R`` after the ``Load`` is shifted
    by it."""
    rewritten = _rewrite(_stores_the_input_then_the_rz)

    assert not _stmts(rewritten, move.LocalRz)[:-1]  # only the residual
    assert len(_stmts(rewritten, move.Store)) == 2
    _assert_exact(_stores_the_input_then_the_rz, rewritten)
