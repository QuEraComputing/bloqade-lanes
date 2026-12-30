"""What to do with an ``R`` gate whose atoms carry different Z frames.

One pulse has one axis angle. When the atoms an ``R`` addresses carry different
pending phases, absorbing them needs one axis per phase, and there are two
exact ways to get there:

* **split** the gate into one ``LocalR`` per distinct phase, each with its own
  shifted axis. Every ``Rz`` stays eliminated, but one pulse becomes several,
  and a ``GlobalR`` becomes local.
* **drain** the conflicting phases as ``LocalRz`` just before the gate, which
  then runs unshifted. The pulse count is unchanged, but ``LocalRz`` survives.

A half turn needs neither: it takes any mix of phases in one pulse (see
``analysis``), so the policy settles one only where that would cost more pulses
later on.

Which is cheaper is a property of the target, not of the commutation, so the
choice is a policy object the analysis consults. The policy sees plain data
only -- the gate's class and its atom groups -- and its answer feeds the
analysis, because a drain resets the phases it emits and so changes every
frame downstream.
"""

from __future__ import annotations

import abc
import enum
from dataclasses import dataclass

from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.dialects import move

from .lattice import Phase

__all__ = [
    "DrainConflicts",
    "FrameConflict",
    "FrameConflictPolicy",
    "FrameGroup",
    "Resolution",
    "SplitConflicts",
]


class Resolution(enum.Enum):
    """How the rewrite resolves a :class:`FrameConflict`."""

    SPLIT = "split"
    """Emit one ``LocalR`` per group, each with its own shifted axis."""

    DRAIN = "drain"
    """Re-emit the non-zero phases as ``LocalRz`` and keep the gate unshifted."""


@dataclass(frozen=True)
class FrameGroup:
    """Atoms an ``R`` gate addresses that carry the same pending phase."""

    phase: Phase
    locations: tuple[LocationAddress, ...]
    """Where the group's atoms sit when the gate runs, in program order."""


@dataclass(frozen=True)
class FrameConflict:
    """An ``R`` gate whose addressed atoms carry two or more distinct phases."""

    gate: type[move.LocalR | move.GlobalR | move.StarR]
    groups: tuple[FrameGroup, ...]
    """At least two groups, with pairwise distinct phases. A group with
    ``phase.is_zero`` holds atoms that carry no pending phase."""


class FrameConflictPolicy(abc.ABC):
    """Decides how to resolve each :class:`FrameConflict`.

    Must be deterministic: it may be consulted more than once for the same
    gate, while the analysis converges or while the rewrite compares two plans.
    """

    @abc.abstractmethod
    def resolve(self, conflict: FrameConflict) -> Resolution: ...


@dataclass(frozen=True)
class SplitConflicts(FrameConflictPolicy):
    """Always split. Removes every ``Rz``; the pipelines' default."""

    def resolve(self, conflict: FrameConflict) -> Resolution:
        return Resolution.SPLIT


@dataclass(frozen=True)
class DrainConflicts(FrameConflictPolicy):
    """Always drain. Never adds a pulse, at the cost of leaving ``LocalRz``."""

    def resolve(self, conflict: FrameConflict) -> Resolution:
        return Resolution.DRAIN
