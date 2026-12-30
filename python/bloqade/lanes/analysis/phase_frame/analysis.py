"""Forward analysis of the Z phase each atom carries through a move program.

The analysis models what happens to the program once every ``LocalRz`` and
``GlobalRz`` has been deleted and its angle carried forward instead, as a
pending *frame* on the atoms it acted on. Two exact identities do most of the work
(angles in turns)::

    R(phi, theta) . Rz(alpha) = Rz(alpha) . R(phi - alpha, theta)
    CZ . Rz(alpha)            = Rz(alpha) . CZ

so a frame passes through ``CZ`` unchanged and is absorbed into the axis of
each later ``R``. Whatever is left at a Z-basis measurement is dropped.

One axis can absorb only one phase, so an ``R`` whose atoms carry different
phases has to be split, or some of the phases drained first. A half turn is the
exception. It anticommutes with Z, which gives a third identity, for *any*
``beta``::

    R(phi, 1/2) . Rz(alpha) = Rz(2 * beta - alpha) . R(phi - beta, 1/2)

One ``beta`` then serves every atom: the gate stays one pulse, and each atom's
phase ``alpha`` becomes ``2 * beta - alpha``.

**Frames belong to atoms, not locations.** Atoms move, so the frame is keyed by
atom id and follows each atom through ``move.Move``. The location -> atom
lookup comes from :class:`~bloqade.lanes.analysis.atom.AtomInterpreter`, whose
converged entries the caller passes in; this analysis re-implements no move
semantics of its own.

**The analysis decides; the rewrite only applies.** Everything the rewrite
needs is recorded here, before any IR changes: the axis shift of each ``R``
gate, or the groups it splits into (:attr:`PhaseFrameAnalysis.gates`), the
``R`` gates by a whole number of turns it deletes
(:attr:`PhaseFrameAnalysis.identities`), and the ``LocalRz`` to re-emit before a
statement (:attr:`PhaseFrameAnalysis.drains`). A drain changes every frame after
it, so the policy that chooses one (:class:`~.policy.FrameConflictPolicy`) is
consulted here, in program order, rather than by the rewrite afterwards.

**Two kinds of failure.** A *barrier* is a statement on the state chain that
this analysis has no rule for, or that a pending frame makes invalid (a
mid-wire initialize). It is recorded with its reason and modelled as a drain:
the frame is re-emitted as ``LocalRz`` just before it, which restores the
original program exactly, and is empty afterwards. If the atom analysis cannot
follow the state past the barrier either -- the usual case for an arch
extension it has no rule for -- the frame after it is
:class:`~.lattice.PhaseFrameUntracked`: nothing is pending, nothing is
attributed to an atom, and every later statement is left as written. Whether a
barrier is an error is the caller's choice (see ``EliminateLocalRz.no_raise``).
Everything else -- a frame that is unknown because two control-flow paths
disagree, a pending frame on a state the atom analysis did not resolve, a call
that could reach the atom state without taking it as an argument -- has no
exact local fallback, and raises :class:`PhaseFrameError` immediately.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Self

from kirin import ir
from kirin.analysis import Forward
from kirin.analysis.forward import ForwardFrame
from kirin.dialects import func

from bloqade.lanes.analysis.atom import (
    AtomState,
    AtomStateData,
    MeasureFuture,
    MoveExecution,
)
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.dialects import move
from bloqade.lanes.types import StateType

from .lattice import (
    Phase,
    PhaseFrame,
    PhaseFrameBottom,
    PhaseFrameLattice,
    PhaseFrameTop,
    PhaseFrameUntracked,
)
from .policy import (
    FrameConflict,
    FrameConflictPolicy,
    FrameGroup,
    Resolution,
    SplitConflicts,
)

__all__ = ["PhaseFrameAnalysis", "PhaseFrameError"]

_HALF_TURN = Phase(Fraction(1, 2))


class PhaseFrameError(ir.ValidationError):
    """The move program is outside what the phase-frame analysis can model.

    A ``kirin`` ``ValidationError``, so it carries the offending node and renders
    with a source hint. Construct it as ``PhaseFrameError(node, "message")``.
    """


def is_state(value: ir.SSAValue) -> bool:
    return value.type.is_structurally_equal(StateType)


def touches_state(method: ir.Method, seen: set[ir.Method] | None = None) -> bool:
    """Whether any statement ``method`` runs takes or makes a ``State``.

    Follows nested ``func.Invoke`` callees. A dynamic ``func.Call`` has no
    callee to inspect, so it counts as touching the state. This is what lets
    an angle kernel such as ``steane_star_theta`` -- a lanes kernel, so its
    dialect group includes ``move`` -- pass as classical: it is the body that
    decides, not the dialects it could have used.
    """
    seen = set() if seen is None else seen
    if method in seen:
        return False
    seen.add(method)
    for stmt in method.callable_region.walk():
        if isinstance(stmt, func.Call):
            return True
        if any(is_state(value) for value in (*stmt.args, *stmt.results)):
            return True
        if isinstance(stmt, func.Invoke) and touches_state(stmt.callee, seen):
            return True
    return False


@dataclass
class PhaseFrameAnalysis(Forward[PhaseFrameLattice]):
    """Pending Z frame on every ``State`` value of a move program.

    Run it on a method whose atom analysis has already converged, passing that
    analysis's ``frame.entries`` as ``atom_entries``. The interpreter's arch
    spec must match the program's address space: post-transversal move IR is
    physically addressed.
    """

    keys = ("lanes.phase_frame",)
    lattice = PhaseFrameLattice

    atom_entries: Mapping[ir.SSAValue, MoveExecution] = field(kw_only=True)
    """Converged :class:`~bloqade.lanes.analysis.atom.AtomInterpreter` entries."""

    policy: FrameConflictPolicy = field(default_factory=SplitConflicts, kw_only=True)
    """Consulted for each ``R`` whose addressed atoms carry different phases."""

    flush_residual: bool = field(default=False, kw_only=True)
    """Drain the whole frame before each measurement instead of dropping the
    measured atoms' phases. See ``EliminateLocalRz.flush_residual``."""

    reflect_half_turns: bool = field(default=True, kw_only=True)
    """Keep a half turn whose atoms disagree as one pulse, instead of asking
    :attr:`policy`. That changes phases which splitting would leave alone, so
    later gates can come to disagree, and it is not always the cheaper choice:
    compare :attr:`extra_pulses` with and without."""

    gates: dict[ir.Statement, tuple[FrameGroup, ...]] = field(init=False)
    """Per ``R`` gate whose axis must move, its sites grouped by how far. One
    group means shift the axis in place; more than one means split."""

    drains: dict[ir.Statement, tuple[FrameGroup, ...]] = field(init=False)
    """``LocalRz`` to emit just before a statement, one per group."""

    barriers: dict[ir.Statement, str] = field(init=False)
    """Statements the frame could not be carried past, with the reason."""

    conflicts: dict[ir.Statement, tuple[FrameConflict, Resolution]] = field(init=False)
    """Every conflict the policy was asked about, and its answer."""

    absorbed: set[ir.Statement] = field(init=False)
    """``LocalRz`` / ``GlobalRz`` folded into a frame, which the rewrite
    deletes. One past a barrier the atom analysis could not follow is not."""

    identities: set[ir.Statement] = field(init=False)
    """``LocalR`` / ``GlobalR`` by a whole number of turns, which the rewrite
    deletes. The frame passes through them untouched."""

    reflected: set[ir.Statement] = field(init=False)
    """Half turns kept as one pulse although their atoms carry different
    phases. One whose axis moves is in :attr:`gates` too, as a single group."""

    stored: PhaseFrame | PhaseFrameUntracked = field(init=False)
    """The frame of the last stored state, mirroring
    ``AtomInterpreter.current_state`` so a ``move.Load`` resumes from the right
    frame."""

    def initialize(self) -> Self:
        self.gates = {}
        self.drains = {}
        self.barriers = {}
        self.conflicts = {}
        self.absorbed = set()
        self.identities = set()
        self.reflected = set()
        self.stored = PhaseFrame()
        return super().initialize()

    @property
    def extra_pulses(self) -> int:
        """Pulses the recorded splits and drains add to the program."""
        return sum(len(groups) - 1 for groups in self.gates.values()) + sum(
            len(drained) for drained in self.drains.values()
        )

    def method_self(self, method: ir.Method) -> PhaseFrameLattice:
        return PhaseFrameBottom()

    def frame_eval(self, frame: ForwardFrame[PhaseFrameLattice], node: ir.Statement):
        """Run ``node``'s rule, unless its state is untracked.

        Past a barrier the atom analysis could not follow, every statement
        runs as written, whatever it is: checked here rather than in each rule.
        """
        if not node.has_trait(ir.IsTerminator) and any(
            isinstance(frame.get(arg), PhaseFrameUntracked)
            for arg in node.args
            if is_state(arg)
        ):
            return self.untracked(node)
        return super().frame_eval(frame, node)

    def untracked(self, node: ir.Statement) -> tuple[PhaseFrameLattice, ...]:
        """``node`` on an untracked state: nothing to record, rewrite or drain."""
        self.gates.pop(node, None)
        self.drains.pop(node, None)
        self.barriers.pop(node, None)
        self.conflicts.pop(node, None)
        self.absorbed.discard(node)
        self.reflected.discard(node)
        # Whatever a Load resumes from past here is downstream of this state
        # (the chain is linear), whether ``node`` stores it, measures it, or
        # hands it to a call that stores its own.
        self.stored = PhaseFrameUntracked()
        return tuple(
            PhaseFrameUntracked() if is_state(result) else PhaseFrameBottom()
            for result in node.results
        )

    # -- lookups ------------------------------------------------------------

    def frame_of(
        self,
        frame: ForwardFrame[PhaseFrameLattice],
        value: ir.SSAValue,
        node: ir.Statement,
    ) -> PhaseFrame:
        lattice = frame.get(value)
        if isinstance(lattice, PhaseFrame):
            return lattice
        if isinstance(lattice, PhaseFrameTop):
            if isinstance(value, ir.BlockArgument):
                reason = "it is passed in, so the caller decides what is pending"
            else:
                reason = "two control-flow paths carrying different frames meet"
            raise PhaseFrameError(
                node, f"the pending Z frame on this state is unknown: {reason}"
            )
        raise PhaseFrameError(node, "no Z frame reached this state")

    def atoms_of(self, value: ir.SSAValue, node: ir.Statement) -> AtomStateData:
        entry = self.atom_entries.get(value)
        if not isinstance(entry, AtomState):
            raise PhaseFrameError(
                node,
                "the atom analysis did not resolve this state, so the atoms "
                "its locations hold are unknown",
            )
        return entry.data

    @staticmethod
    def atoms_at(
        atoms: AtomStateData, locations: Iterable[LocationAddress]
    ) -> list[int]:
        """Atom ids at ``locations``, skipping empty sites."""
        return [
            atom
            for location in locations
            if (atom := atoms.get_qubit(location)) is not None
        ]

    # -- grouping -----------------------------------------------------------

    @staticmethod
    def groups_at(
        frame: PhaseFrame,
        atoms: AtomStateData,
        locations: Iterable[LocationAddress],
    ) -> tuple[FrameGroup, ...]:
        """``locations`` grouped by the phase of the atom each one holds.

        Groups come in order of first appearance, and keep their locations in
        the order given. An empty site carries no atom and so no phase; it joins
        the first group rather than starting one of its own, since a pulse on
        an empty site does nothing whatever its axis.
        """
        by_phase: dict[Phase, list[LocationAddress]] = {}
        empty: list[LocationAddress] = []
        for location in locations:
            atom = atoms.get_qubit(location)
            if atom is None:
                empty.append(location)
            else:
                by_phase.setdefault(frame[atom], []).append(location)

        if not by_phase:
            return (FrameGroup(Phase.zero(), tuple(empty)),)
        groups = [FrameGroup(phase, tuple(locs)) for phase, locs in by_phase.items()]
        if empty:
            groups[0] = FrameGroup(groups[0].phase, groups[0].locations + tuple(empty))
        return tuple(groups)

    @staticmethod
    def occupied_locations(atoms: AtomStateData) -> list[LocationAddress]:
        """Every occupied location, in atom-id order."""
        return [
            atoms.qubit_to_locations[atom] for atom in sorted(atoms.qubit_to_locations)
        ]

    @staticmethod
    def drain_groups(frame: PhaseFrame, atoms: AtomStateData) -> tuple[FrameGroup, ...]:
        """The ``LocalRz`` that re-emit ``frame``, one per distinct phase.

        Atoms come in id order. An atom the frame names but the state no
        longer holds has nowhere to emit to and is skipped.
        """
        by_phase: dict[Phase, list[LocationAddress]] = {}
        for atom in sorted(frame):
            location = atoms.qubit_to_locations.get(atom)
            if location is not None:
                by_phase.setdefault(frame[atom], []).append(location)
        return tuple(FrameGroup(phase, tuple(locs)) for phase, locs in by_phase.items())

    # -- shared transfer functions -------------------------------------------

    def barrier(
        self,
        node: ir.Statement,
        reason: str,
        before: PhaseFrame,
        atoms: AtomStateData,
    ) -> PhaseFrame:
        """Record ``node`` as a barrier and drain the whole frame before it.

        The drain leaves nothing pending anywhere, so the stored frame empties
        too: a ``move.Load`` past the barrier would otherwise pick the drained
        phases up again from the last ``move.Store`` before it.
        """
        self.barriers[node] = reason
        self.gates.pop(node, None)
        drained = self.drain_groups(before, atoms)
        if drained:
            self.drains[node] = drained
        else:
            self.drains.pop(node, None)
        if isinstance(self.stored, PhaseFrame):
            self.stored = PhaseFrame()
        return PhaseFrame()

    def after_barrier(
        self, state: ir.SSAValue, frame: PhaseFrame
    ) -> PhaseFrame | PhaseFrameUntracked:
        """``frame`` on ``state``, or untracked where the atom analysis lost it.

        Only sound for the empty frame a barrier leaves: untracked promises
        that nothing is pending.
        """
        assert not frame, "only a drained frame can become untracked"
        if isinstance(self.atom_entries.get(state), AtomState):
            return frame
        return PhaseFrameUntracked()

    def r_gate(
        self,
        node: move.LocalR | move.GlobalR | move.StarR,
        before: PhaseFrame,
        groups: tuple[FrameGroup, ...],
    ) -> PhaseFrame:
        """Absorb ``before`` into ``node``'s axis, resolving any conflict.

        A half turn takes any mix of phases in one pulse (:meth:`half_turn`).
        For any other gate the policy decides whether to split or drain.

        A ``LocalR`` or ``GlobalR`` by a whole number of turns is ``1`` or
        ``-1`` on each atom it touches, a global phase, whatever its axis: it
        is recorded for deletion instead, so a conflict on it never splits
        pulses that do nothing. ``StarR`` gets neither rule: its angle is
        logical, and the pulses the transversal rewrite makes of it need not be
        whole or half turns.
        """
        self.drains.pop(node, None)
        self.conflicts.pop(node, None)
        self.gates.pop(node, None)
        self.identities.discard(node)
        self.reflected.discard(node)

        if (
            isinstance(node, (move.LocalR, move.GlobalR))
            and Phase.of(node.rotation_angle).is_zero
        ):
            self.identities.add(node)
            return before

        if len(groups) == 1:
            if not groups[0].phase.is_zero:
                self.gates[node] = groups
            return before

        if (
            self.reflect_half_turns
            and isinstance(node, (move.LocalR, move.GlobalR))
            and Phase.of(node.rotation_angle) == _HALF_TURN
        ):
            return self.half_turn(node, before, groups)

        conflict = FrameConflict(type(node), groups)
        resolution = self.policy.resolve(conflict)
        self.conflicts[node] = (conflict, resolution)

        if resolution is Resolution.SPLIT:
            self.gates[node] = groups
            return before

        # Drain the addressed atoms' phases. They are then all zero, so the
        # gate runs exactly as written. An empty site has no phase to drain,
        # so it is left out of the drain's LocalRz.
        atoms = self.atoms_of(node.current_state, node)
        drained = tuple(
            FrameGroup(group.phase, occupied)
            for group in groups
            if not group.phase.is_zero
            and (
                occupied := tuple(
                    loc for loc in group.locations if atoms.get_qubit(loc) is not None
                )
            )
        )
        self.drains[node] = drained
        return before.drop(
            self.atoms_at(atoms, (loc for group in drained for loc in group.locations))
        )

    def half_turn(
        self,
        node: move.LocalR | move.GlobalR,
        before: PhaseFrame,
        groups: tuple[FrameGroup, ...],
    ) -> PhaseFrame:
        """Carry ``before`` through a half turn in one pulse.

        Shifting the axis by ``beta`` turns each addressed atom's phase
        ``alpha`` into ``2 * beta - alpha``, exactly, for any ``beta``. The
        choice only affects how well the atoms agree afterwards, and so how
        often a later gate splits: take the ``beta`` that leaves the fewest
        distinct phases on the machine, then the one that changes the fewest
        atoms, then zero, which leaves the gate as written. The candidates are
        zero and the constant phases the atoms carry, each of which leaves the
        atoms carrying it alone; see :meth:`Phase.reflect` for why a symbolic
        one is not among them.
        """
        atoms = self.atoms_of(node.current_state, node)
        locations = tuple(loc for group in groups for loc in group.locations)
        addressed = self.atoms_at(atoms, locations)

        def disruption(beta: Phase) -> tuple[int, int]:
            after = before.reflect(addressed, beta)
            return (
                len({after[atom] for atom in atoms.qubit_to_locations}),
                sum(after[atom] != before[atom] for atom in addressed),
            )

        carried = [group.phase for group in groups if group.phase.is_constant]
        beta = min([Phase.zero(), *carried], key=disruption)
        self.reflected.add(node)
        if not beta.is_zero:
            self.gates[node] = (FrameGroup(beta, locations),)
        return before.reflect(addressed, beta)

    def measured(
        self,
        node: move.Measure | move.EndMeasure,
        before: PhaseFrame,
        future: ir.SSAValue,
    ) -> PhaseFrame:
        """The frame after a Z-basis measurement of ``node``'s zones.

        A measured atom is left in a Z eigenstate, where any pending Z phase is
        a global phase on that outcome's branch, so its phase is dropped --
        mid-circuit as much as at the end. Under ``flush_residual`` the whole
        frame is drained before the measurement instead.
        """
        self.drains.pop(node, None)
        if self.flush_residual:
            drained = self.drain_groups(before, self.atoms_of(node.current_state, node))
            if drained:
                self.drains[node] = drained
            return PhaseFrame()

        result = self.atom_entries.get(future)
        if not isinstance(result, MeasureFuture):
            raise PhaseFrameError(
                node,
                "the atom analysis did not resolve this measurement, so which "
                "atoms it reads is unknown",
            )
        measured = [
            atom for occupancy in result.results.values() for atom in occupancy.values()
        ]
        return before.drop(measured)

    # -- statements without a rule --------------------------------------------

    def eval_fallback(self, frame: ForwardFrame[PhaseFrameLattice], node: ir.Statement):
        """No rule for ``node``: a barrier if it is on the state chain, else inert.

        Unlike native IR, move IR threads the atom state through explicit
        ``State`` values, so whether a statement can touch an atom is a fact
        about its operands, not a guess: a statement that takes no ``State``
        and makes none cannot reach an atom. Such a statement is classical
        (angle arithmetic, measurement-result plumbing, annotations) and
        passes through.

        Two exceptions keep that rule sound. A statement with a region, or a
        call into a kernel with a ``State`` anywhere in its body, could reach
        the state through ``move.Load`` without taking it as an argument; and a
        statement that produces a ``State`` without consuming one starts a
        chain this analysis cannot place. Neither has an exact local
        fallback, so both raise.
        """
        states = [arg for arg in node.args if is_state(arg)]
        if states:
            before = self.frame_of(frame, states[0], node)
            after = self.barrier(
                node,
                f"{node.name} has no phase-frame rule, so its effect on a pending "
                "Z frame is unknown. Register one -- as a pass-through if it is "
                "phase-neutral -- rather than letting it pass silently.",
                before,
                self.atoms_of(states[0], node),
            )
            if not any(is_state(result) for result in node.results):
                # It takes the state and hands none on -- a call -- so what a
                # later Load sees is whatever it stored, which the atom
                # analysis cannot see either: atoms may have moved since the
                # last Store it did see. Nothing is pending, so resume untracked.
                self.stored = PhaseFrameUntracked()
            return tuple(
                (
                    self.after_barrier(result, after)
                    if is_state(result)
                    else PhaseFrameBottom()
                )
                for result in node.results
            )

        if any(is_state(result) for result in node.results):
            raise PhaseFrameError(
                node,
                f"{node.name} produces an atom state without consuming one, so "
                "the frame it starts from is unknown",
            )
        if node.regions or isinstance(node, func.Call):
            raise PhaseFrameError(
                node,
                f"{node.name} could reach the atom state through code this "
                "analysis cannot see",
            )
        if isinstance(node, func.Invoke) and touches_state(node.callee):
            raise PhaseFrameError(
                node,
                f"{node.callee.sym_name} uses the atom state internally, so "
                "it could change it without taking it as an argument",
            )
        return tuple(PhaseFrameBottom() for _ in node.results)
