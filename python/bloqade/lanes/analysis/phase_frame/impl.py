"""Phase-frame transfer functions for the move dialect.

Every statement that consumes a ``State`` has a rule here; one that does not
reaches ``PhaseFrameAnalysis.eval_fallback`` and becomes a barrier. That keeps
dispatch exhaustive: an arch-extension ``StatefulStatement`` (e.g.
``gemini.logical.SiteBusMove``) is refused rather than guessed at. None of
these rules runs on an untracked state: ``PhaseFrameAnalysis.frame_eval``
passes such a statement through as written.
"""

from __future__ import annotations

from itertools import chain

from kirin import interp
from kirin.analysis.forward import ForwardFrame
from kirin.dialects import func

from bloqade.lanes.dialects import move

from .analysis import PhaseFrameAnalysis
from .lattice import Phase, PhaseFrameBottom, PhaseFrameLattice

Frame_ = ForwardFrame[PhaseFrameLattice]


@move.dialect.register(key="lanes.phase_frame")
class MoveMethods(interp.MethodTable):
    # --- pass-through: no phase, frame unchanged ---

    @interp.impl(move.CZ)  # diagonal on each atom independently
    @interp.impl(move.StarRz)  # diagonal; its own rotation is kept
    @interp.impl(move.Move)  # the frame is keyed by atom, and atoms keep their id
    def passthrough(
        self,
        interp_: PhaseFrameAnalysis,
        frame: Frame_,
        stmt: move.StatefulStatement,
    ):
        return (interp_.frame_of(frame, stmt.current_state, stmt),)

    @interp.impl(move.Load)
    def load(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.Load):
        return (interp_.stored,)

    @interp.impl(move.Store)
    def store(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.Store):
        interp_.stored = interp_.frame_of(frame, stmt.current_state, stmt)
        return ()

    @interp.impl(move.Fill)
    def fill(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.Fill):
        # Freshly loaded atoms start with no phase. Dropping their ids matters
        # only if the atom analysis reuses an id, but it is never wrong.
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        after = interp_.atoms_of(stmt.result, stmt)
        return (before.drop(interp_.atoms_at(after, stmt.location_addresses)),)

    # --- Rz: absorbed into the frame, and deleted by the rewrite ---

    @interp.impl(move.LocalRz)
    def local_rz(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.LocalRz):
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        atoms = interp_.atoms_of(stmt.current_state, stmt)
        interp_.absorbed.add(stmt)
        return (
            before.add(
                interp_.atoms_at(atoms, stmt.location_addresses),
                Phase.of(stmt.rotation_angle),
            ),
        )

    @interp.impl(move.GlobalRz)
    def global_rz(
        self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.GlobalRz
    ):
        # Uniform over every atom present, so it never makes frames disagree.
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        atoms = interp_.atoms_of(stmt.current_state, stmt)
        interp_.absorbed.add(stmt)
        return (
            before.add(atoms.qubit_to_locations.keys(), Phase.of(stmt.rotation_angle)),
        )

    # --- R: the frame is absorbed into the axis ---

    @interp.impl(move.LocalR)
    # In logical move IR, STAR-R is a logical rotation about an equatorial
    # axis, so the same identity holds on its logical qubits. After the
    # transversal rewrite it is a plain LocalR on the support atoms.
    @interp.impl(move.StarR)
    def local_r(
        self,
        interp_: PhaseFrameAnalysis,
        frame: Frame_,
        stmt: move.LocalR | move.StarR,
    ):
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        atoms = interp_.atoms_of(stmt.current_state, stmt)
        groups = interp_.groups_at(before, atoms, stmt.location_addresses)
        return (interp_.r_gate(stmt, before, groups),)

    @interp.impl(move.GlobalR)
    def global_r(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.GlobalR):
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        atoms = interp_.atoms_of(stmt.current_state, stmt)
        groups = interp_.groups_at(before, atoms, interp_.occupied_locations(atoms))
        return (interp_.r_gate(stmt, before, groups),)

    # --- initialize: only valid at the head of a wire ---

    @interp.impl(move.LogicalInitialize)
    @interp.impl(move.PhysicalInitialize)
    def initialize(
        self,
        interp_: PhaseFrameAnalysis,
        frame: Frame_,
        stmt: move.LogicalInitialize | move.PhysicalInitialize,
    ):
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        atoms = interp_.atoms_of(stmt.current_state, stmt)
        locations = (
            chain.from_iterable(stmt.location_addresses)
            if isinstance(stmt, move.PhysicalInitialize)
            else stmt.location_addresses
        )
        if any(not before[atom].is_zero for atom in interp_.atoms_at(atoms, locations)):
            return (
                interp_.barrier(
                    stmt,
                    f"{stmt.name} reached with a pending Z frame on the atoms it "
                    "prepares. Initialization sits at the head of a wire, so a "
                    "phase pending here means a gate ran on those atoms first.",
                    before,
                    atoms,
                ),
            )
        interp_.barriers.pop(stmt, None)
        interp_.drains.pop(stmt, None)
        return (before,)

    # --- measurement: Z basis, so a pending phase on a measured atom is moot ---

    @interp.impl(move.Measure)
    def measure(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.Measure):
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        after = interp_.measured(stmt, before, stmt.future)
        # Mirrors AtomInterpreter, which stores the measured state here too.
        interp_.stored = after
        return (after, PhaseFrameBottom())

    @interp.impl(move.EndMeasure)
    def end_measure(
        self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: move.EndMeasure
    ):
        before = interp_.frame_of(frame, stmt.current_state, stmt)
        # Mirrors AtomInterpreter, which stores the measured state here.
        interp_.stored = interp_.measured(stmt, before, stmt.result)
        return (PhaseFrameBottom(),)


@func.dialect.register(key="lanes.phase_frame")
class FuncMethods(interp.MethodTable):
    @interp.impl(func.Return)
    def return_(self, interp_: PhaseFrameAnalysis, frame: Frame_, stmt: func.Return):
        return interp.ReturnValue(frame.get(stmt.value))


__all__ = ["FuncMethods", "MoveMethods"]
