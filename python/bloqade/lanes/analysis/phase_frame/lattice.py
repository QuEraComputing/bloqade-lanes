"""Lattice for the phase-frame analysis: pending Z rotation per atom.

A :class:`Phase` is an exact, symbolic angle in turns: a rational constant plus
an integer combination of SSA values. A :class:`PhaseFrame` maps atom ids to the
phase each one carries; it is the lattice value attached to every ``State`` SSA
value in a move program.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import final

from kirin import ir
from kirin.lattice import BoundedLattice, SingletonMeta

from bloqade.lanes.utils import constant_float

__all__ = [
    "Phase",
    "PhaseFrame",
    "PhaseFrameBottom",
    "PhaseFrameLattice",
    "PhaseFrameTop",
    "PhaseFrameUntracked",
]


@dataclass(frozen=True, eq=False)
class Phase:
    """A Z rotation angle in turns: ``constant + sum(k * value for value, k in symbols)``.

    **Why exact.** Two atoms belong to the same group -- and so can share one
    ``R`` pulse -- exactly when their phases are equal, so equality has to be
    exact. Floating-point addition is not associative: an atom that saw
    ``Rz(0.1)`` then ``Rz(0.2)`` would compare unequal to one that saw them the
    other way round, and the rewrite would split a gate for nothing. The
    constant part is therefore a ``Fraction`` built from each literal's exact
    binary value, and it is converted back to a float once, when the rewrite
    emits it.

    **Why symbolic.** Angles are not always literals: the STAR gadget's angle is
    a ``func.Invoke`` result. A non-literal angle is kept as the SSA value that
    holds it, with an integer count of how many times it has been added.
    Equality compares the counts as a multiset, so the order the symbols were
    met in does not matter; ``symbols`` keeps that order only so the emitted
    arithmetic is deterministic.

    The constant is reduced mod 1. ``Rz`` has period one turn up to a global
    phase, so ``Rz(1)`` is the identity on every observable, and a frame of
    exactly one turn must read as no frame at all rather than force a split.
    Symbolic parts cannot be reduced: their value is not known here. A symbol
    whose count comes to zero is dropped, so a phase that cancels is zero.
    """

    constant: Fraction = Fraction(0)
    symbols: tuple[tuple[ir.SSAValue, int], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "constant", Fraction(self.constant) % 1)
        object.__setattr__(
            self, "symbols", tuple((v, count) for v, count in self.symbols if count)
        )

    @classmethod
    def zero(cls) -> Phase:
        return cls()

    @classmethod
    def of(cls, angle: ir.SSAValue) -> Phase:
        """The phase a rotation by ``angle`` adds."""
        value = constant_float(angle)
        if value is not None:
            return cls(Fraction(value))
        return cls(symbols=((angle, 1),))

    @property
    def is_zero(self) -> bool:
        return self.constant == 0 and not self.symbols

    @property
    def is_constant(self) -> bool:
        return not self.symbols

    def __add__(self, other: Phase) -> Phase:
        counts = dict(self.symbols)
        for value, count in other.symbols:
            counts[value] = counts.get(value, 0) + count
        return Phase(self.constant + other.constant, tuple(counts.items()))

    def reflect(self, about: Phase) -> Phase:
        """``2 * about - self``: what a half turn whose axis moves by ``about``
        leaves of this phase.

        ``about`` must be constant, so a symbol is only ever negated. Doubling
        one would double its count at each half turn in a chain, and with it
        the rounding error of the angle the count multiplies. A constant is
        exact, and reduced mod 1, however often it is doubled.
        """
        assert about.is_constant, "reflecting about a symbolic phase doubles it"
        return Phase(
            2 * about.constant - self.constant,
            tuple((value, -count) for value, count in self.symbols),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Phase):
            return NotImplemented
        return self.constant == other.constant and dict(self.symbols) == dict(
            other.symbols
        )

    def __hash__(self) -> int:
        return hash((self.constant, frozenset(self.symbols)))

    def __repr__(self) -> str:
        terms = [str(self.constant)] if self.constant or not self.symbols else []
        terms += [
            f"{count}*{value.name or value}" if count != 1 else str(value.name or value)
            for value, count in self.symbols
        ]
        return f"Phase({' + '.join(terms)})"


class PhaseFrameLattice(BoundedLattice["PhaseFrameLattice"]):
    """Pending Z frame on a ``State`` SSA value.

    Every other SSA value -- angles, measurement futures, results -- is
    :class:`PhaseFrameBottom`: it carries no frame.
    """

    @classmethod
    def top(cls) -> PhaseFrameLattice:
        return PhaseFrameTop()

    @classmethod
    def bottom(cls) -> PhaseFrameLattice:
        return PhaseFrameBottom()

    def is_subseteq(self, other: PhaseFrameLattice) -> bool:
        if isinstance(self, PhaseFrameBottom) or isinstance(other, PhaseFrameTop):
            return True
        if isinstance(other, PhaseFrameBottom) or isinstance(self, PhaseFrameTop):
            return False
        if isinstance(other, PhaseFrameUntracked):
            # Untracked promises only that nothing is pending, which an empty
            # frame keeps and a pending phase breaks.
            return isinstance(self, PhaseFrameUntracked) or not self
        if isinstance(self, PhaseFrameUntracked):
            return False
        assert isinstance(self, PhaseFrame) and isinstance(other, PhaseFrame)
        return self.phases == other.phases

    def join(self, other: PhaseFrameLattice) -> PhaseFrameLattice:
        if self.is_subseteq(other):
            return other
        if other.is_subseteq(self):
            return self
        # Two different frames meeting at a control-flow join. There is no one
        # frame to carry forward, so the state's frame is unknown.
        return self.top()

    def meet(self, other: PhaseFrameLattice) -> PhaseFrameLattice:
        if self.is_subseteq(other):
            return self
        if other.is_subseteq(self):
            return other
        return self.bottom()


@final
@dataclass(eq=False)
class PhaseFrameTop(PhaseFrameLattice, metaclass=SingletonMeta):
    """The frame is unknown: two different frames met at a control-flow join."""


@final
@dataclass(eq=False)
class PhaseFrameBottom(PhaseFrameLattice, metaclass=SingletonMeta):
    """Not a ``State`` value, or not reached."""


@final
@dataclass(eq=False)
class PhaseFrameUntracked(PhaseFrameLattice, metaclass=SingletonMeta):
    """Nothing is pending, and nothing from here on is rewritten.

    The state after a barrier the atom analysis could not follow: which atom
    sits where is unknown from there, so no later phase can be attributed to an
    atom. The barrier drained the whole frame, so running every later statement
    exactly as written is exact. Sits above the empty frame, and below top.
    """


@final
@dataclass(eq=False)
class PhaseFrame(PhaseFrameLattice):
    """Pending phase per atom id. Atoms without an entry carry none.

    Treat as immutable: every operation returns a new frame. Zero phases are
    never stored, so "no entry" and "zero phase" are the same statement and
    two frames are equal exactly when their non-zero phases are.
    """

    phases: Mapping[int, Phase] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.phases = {
            atom: phase for atom, phase in self.phases.items() if not phase.is_zero
        }

    def __getitem__(self, atom: int) -> Phase:
        return self.phases.get(atom, Phase.zero())

    def __iter__(self) -> Iterator[int]:
        return iter(self.phases)

    def __len__(self) -> int:
        return len(self.phases)

    def __bool__(self) -> bool:
        return bool(self.phases)

    def add(self, atoms: Iterable[int], phase: Phase) -> PhaseFrame:
        """Add ``phase`` to every atom in ``atoms``."""
        phases = dict(self.phases)
        for atom in atoms:
            phases[atom] = phases.get(atom, Phase.zero()) + phase
        return PhaseFrame(phases)

    def reflect(self, atoms: Iterable[int], about: Phase) -> PhaseFrame:
        """Replace the phase of every atom in ``atoms`` by :meth:`Phase.reflect`.

        An atom without an entry carries zero, which reflects to
        ``2 * about``.
        """
        return PhaseFrame(
            {**self.phases, **{atom: self[atom].reflect(about) for atom in atoms}}
        )

    def drop(self, atoms: Iterable[int]) -> PhaseFrame:
        """Forget the phase of every atom in ``atoms``."""
        dropped = set(atoms)
        return PhaseFrame(
            {atom: phase for atom, phase in self.phases.items() if atom not in dropped}
        )

    def __repr__(self) -> str:
        return f"PhaseFrame({dict(self.phases)!r})"
