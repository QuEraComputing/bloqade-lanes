"""Replay a plan through the Rust execution model, independently of the encoding.

A plan the SAT solver returns is only as trustworthy as the encoding that
produced it, so every plan is re-checked here against the authoritative
rules: ``AtomStateData.validate_moves`` (static lane-group rules S1-S5 via
``ArchSpec.check_lanes``, occupancy rules D1-D3) plus the three search-model
rules that the validator does not know about: blocked sites are never a lane
source (B1), every shot moves an atom (B2), and a shot drives at most the
AOD capacity of columns and rows (B3). Blocked sites are held by phantom
atoms, so landing on one is a D2 violation.
"""

from __future__ import annotations

from collections.abc import Sequence

from bloqade.lanes.bytecode._native import AtomStateData, LaneAddress, LocationAddress
from bloqade.lanes.bytecode.exceptions import MoveValidationError

from .model import RoutingInstance


class PlanError(AssertionError):
    """The plan breaks a rule of the execution or search model."""


def replay(
    instance: RoutingInstance,
    layers: Sequence[Sequence[LaneAddress]],
    milestones: Sequence[int] = (),
) -> list[dict[int, int]]:
    """Execute ``layers`` from the instance's initial state.

    Returns the state after every shot (``states[0]`` is the initial state)
    as ``qubit -> location index`` maps, phantoms excluded. Raises
    :class:`PlanError` on the first violation, and if the final state does
    not meet the targets. With lookahead (``instance.next_pairs``),
    ``milestones`` gives the step of the current layer's CZ, which is checked
    there.
    """
    model = instance.model
    arch = model.arch
    qubit_locs: dict[int, LocationAddress] = {
        q: model.locations[v] for q, v in instance.initial.items()
    }
    phantom_base = max(qubit_locs, default=-1) + 1
    phantoms = {
        phantom_base + i: model.locations[v]
        for i, v in enumerate(sorted(instance.blocked))
    }
    state = AtomStateData.from_qubit_locations({**qubit_locs, **phantoms})
    blocked_enc = {model.locations[v].encode() for v in instance.blocked}

    def snapshot(st: AtomStateData) -> dict[int, int]:
        return {
            q: model.index_of(loc)
            for q, loc in st.qubit_to_locations.items()
            if q < phantom_base
        }

    states = [snapshot(state)]
    for s, layer in enumerate(layers):
        lanes = list(layer)
        if not lanes:
            raise PlanError(f"shot {s} is empty")
        srcs: list[LocationAddress] = []
        for lane in lanes:
            ends = arch.lane_endpoints(lane)
            if ends is None:
                raise PlanError(f"shot {s}: lane {lane} does not resolve")
            srcs.append(ends[0])
            if ends[0].encode() in blocked_enc:
                raise PlanError(f"shot {s}: lane {lane} leaves a blocked site (B1)")
        if model.capacity is not None:
            xs: set[float] = set()
            ys: set[float] = set()
            for src in srcs:
                pos = arch.location_position(src)
                assert pos is not None
                xs.add(pos[0])
                ys.add(pos[1])
            cx, cy = model.capacity
            if len(xs) > cx or len(ys) > cy:
                raise PlanError(
                    f"shot {s}: {len(xs)}x{len(ys)} tones exceed capacity {cx}x{cy} (B3)"
                )
        try:
            token = state.validate_moves(lanes, arch)
        except MoveValidationError as err:
            raise PlanError(f"shot {s} rejected by validate_moves: {err}") from err
        if not any(q < phantom_base for q, *_ in token.movers):
            raise PlanError(f"shot {s} moves no atom (B2)")
        state = state.apply_validated(token)
        states.append(snapshot(state))

    final = states[-1]
    for q, goal in instance.target.items():
        if final.get(q) != goal:
            raise PlanError(
                f"atom {q} ends at {model.locations[final[q]]}, "
                f"not its target {model.locations[goal]}"
            )
    if instance.next_pairs:
        if len(milestones) != 1 or not 0 <= milestones[0] < len(states):
            raise PlanError("a lookahead plan needs the step of the current CZ")
        if not instance.layer_reached(instance.pairs, states[milestones[0]]):
            raise PlanError(f"the current layer is not placed at step {milestones[0]}")
    for a, b in instance.final_pairs:
        partner = arch.get_cz_partner(model.locations[final[a]])
        if partner is None or partner.encode() != model.locations[final[b]].encode():
            raise PlanError(f"pair ({a}, {b}) does not end in one entangling slot")
    if not instance.goal_reached(final):
        raise PlanError("two spectators end in one entangling slot")
    return states
