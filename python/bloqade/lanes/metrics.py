from dataclasses import dataclass, field
from typing import Any

from bloqade.analysis.fidelity import FidelityAnalysis, FidelityRange
from kirin import ir

from bloqade.lanes.analysis.atom.atom_state_data import AtomStateData
from bloqade.lanes.analysis.layout import LayoutHeuristicABC
from bloqade.lanes.analysis.placement.strategy import PlacementStrategyABC
from bloqade.lanes.arch.gemini.physical import get_arch_spec as get_physical_arch_spec
from bloqade.lanes.arch.metrics import MoveMetricCalculator
from bloqade.lanes.bytecode.encoding import MoveType
from bloqade.lanes.dialects import move
from bloqade.lanes.heuristics.logical import layout as logical_layout
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.lanes.passes import SequentialPlacePass
from bloqade.lanes.rewrite.eliminate_local_rz import EliminateLocalRz
from bloqade.lanes.rewrite.move2squin.noise import LogicalNoiseModelABC
from bloqade.lanes.transform import (
    LogicalNativeToPlace,
    MoveToSquinLogical,
    PlaceToMove,
    transversal_rewrites,
)


@dataclass(frozen=True)
class KernelFidelityMetrics:
    """Fidelity metrics computed from a physical noisy SQuin kernel."""

    gate_fidelities: list[float]
    gate_fidelity_product: float


@dataclass(frozen=True)
class KernelMoveMetrics:
    """Move metadata computed from a compiled Move kernel."""

    approx_lane_parallelism: float
    moved_lane_count: int


@dataclass(frozen=True)
class UsedBuses:
    """Per-move-event usage counts for transport buses.

    Each dictionary value counts the number of move events using a bus. Zone keys are global bus IDs,
    while word and site keys are ``(zone_id, bus_id)`` pairs.

    `zone` maps an integer `bus_id` to an integer count for how many times the zone bus with bus `bus_id` was used.
    `word` maps a tuple `(zone_id, bus_id)` to an integer count for how many times the word bus with id `bus_id` in zone `zone_id` was used.
    `site` maps a tuple `(zone_id, bus_id)` to an integer count for how many times the site bus with id `bus_id` in zone `zone_id` was used.
    """

    zone: dict[int, int] = field(default_factory=dict)
    word: dict[tuple[int, int], int] = field(default_factory=dict)
    site: dict[tuple[int, int], int] = field(default_factory=dict)


def get_used_buses(move_kernel: ir.Method) -> UsedBuses:
    """Count per-move-event usage of zone, word, and site buses.

    For a given move kernel, outputs a `UsedBuses` class that counts how many times
    each zone, word, and site bus was used in the program.
    """
    zone_buses: dict[int, int] = {}
    word_buses: dict[tuple[int, int], int] = {}
    site_buses: dict[tuple[int, int], int] = {}

    for statement in move_kernel.callable_region.walk():
        if not isinstance(statement, move.Move):
            continue

        event_zone_buses: set[int] = set()
        event_word_buses: set[tuple[int, int]] = set()
        event_site_buses: set[tuple[int, int]] = set()
        for lane in statement.lanes:
            if lane.move_type == MoveType.ZONE:
                event_zone_buses.add(lane.bus_id)
            elif lane.move_type == MoveType.WORD:
                event_word_buses.add((lane.zone_id, lane.bus_id))
            elif lane.move_type == MoveType.SITE:
                event_site_buses.add((lane.zone_id, lane.bus_id))

        for bus in event_zone_buses:
            zone_buses[bus] = zone_buses.get(bus, 0) + 1
        for bus in event_word_buses:
            word_buses[bus] = word_buses.get(bus, 0) + 1
        for bus in event_site_buses:
            site_buses[bus] = site_buses.get(bus, 0) + 1

    return UsedBuses(
        zone=dict(sorted(zone_buses.items())),
        word=dict(sorted(word_buses.items())),
        site=dict(sorted(site_buses.items())),
    )


@dataclass(frozen=True)
class MoveTimeEvent:
    """Per-move event timing details in microseconds."""

    event_index: int
    lane_count: int
    move_type: str
    bus_id: int
    direction: str
    lane_durations_us: list[float]
    event_duration_us: float
    segment_distances_um: list[float]
    segment_durations_us: list[float]
    pick_time_us: float
    drop_time_us: float
    timing_model: str


@dataclass(frozen=True)
class KernelMoveTimeMetrics:
    """Move timing metrics computed from a compiled Move kernel."""

    total_move_time_us: float
    events: list[MoveTimeEvent]
    timing_model: str


def _logical_squin_to_move(
    mt: ir.Method,
    *,
    layout_heuristic: LayoutHeuristicABC,
    placement_strategy: PlacementStrategyABC,
    transversal_rewrite: bool = False,
) -> ir.Method:
    """Compile a logical squin kernel to the move dialect via the canonical stages.

    Mirrors the removed ``upstream.squin_to_move`` logical path: the heuristic's
    ``arch_spec`` is forwarded to the native stage so the post-unroll address and
    duplicate-address validation runs, then place-optimize and lower to moves.

    Pass ``transversal_rewrite=True`` when the result will go through
    ``transversal_rewrites``, as ``LogicalPipeline`` does. That lowering
    assumes the Steane conventions this flag applies at the native stage (the
    ``S``/``SqrtX`` adjoint swap and the ``StarR`` axis negation); without it
    the physical program implements a different logical circuit.
    """
    place = LogicalNativeToPlace(
        arch_spec=getattr(layout_heuristic, "arch_spec", None),
        transversal_rewrite=transversal_rewrite,
    ).emit(mt)
    SequentialPlacePass(place.dialects)(place)
    return PlaceToMove(
        layout_heuristic=layout_heuristic,
        placement_strategy=placement_strategy,
        insert_initialize=True,
    ).emit(place)


@dataclass
class Metrics:
    """Unified metrics computation for the lanes pipeline.

    Owns kernel-level analysis methods and delegates all move-metric
    computation (lane durations, costs, distances) to a
    ``MoveMetricCalculator`` instance.
    """

    arch_spec: Any  # ArchSpec — use Any to avoid circular import
    noise_model: LogicalNoiseModelABC | None = None
    move_calc: MoveMetricCalculator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.move_calc = MoveMetricCalculator(arch_spec=self.arch_spec)

    # --- Private helpers ---

    def _compile_to_noisy_physical_squin(
        self,
        mt: ir.Method,
        *,
        placement_strategy: PlacementStrategyABC,
    ) -> ir.Method:
        noise_model: LogicalNoiseModelABC
        if self.noise_model is None:
            noise_model = generate_logical_noise_model()
        elif isinstance(self.noise_model, LogicalNoiseModelABC):
            noise_model = self.noise_model
        else:
            noise_model = generate_logical_noise_model()

        move_mt = _logical_squin_to_move(
            mt,
            layout_heuristic=logical_layout.LogicalLayoutHeuristic(),
            placement_strategy=placement_strategy,
            transversal_rewrite=True,
        )
        move_mt = transversal_rewrites(move_mt)
        # Post-transversal move IR is physically addressed (the Steane
        # expansion emits one lane per physical site), so the emit-time
        # atom analysis and noise insertion must run against the physical
        # arch spec — ``self.arch_spec`` (logical) only drives placement.
        # Rz elimination runs here as it does in LogicalPipeline, so the
        # fidelity estimate covers the pulses that pipeline emits.
        EliminateLocalRz(move_mt.dialects, arch_spec=get_physical_arch_spec())(move_mt)
        transformer = MoveToSquinLogical(
            arch_spec=get_physical_arch_spec(),
            noise_model=noise_model,
            add_noise=True,
            aggressive_unroll=False,
        )
        return transformer.emit(move_mt)

    # --- High-level analysis methods ---

    def analyze_fidelity(
        self,
        mt: ir.Method,
        *,
        placement_strategy: PlacementStrategyABC,
    ) -> KernelFidelityMetrics:
        physical_squin = self._compile_to_noisy_physical_squin(
            mt,
            placement_strategy=placement_strategy,
        )
        analysis = FidelityAnalysis(physical_squin.dialects)
        analysis.run(physical_squin)
        gate_fidelities = [_collapse_range(fid) for fid in analysis.gate_fidelities]
        return KernelFidelityMetrics(
            gate_fidelities=gate_fidelities,
            gate_fidelity_product=_product_fidelity(gate_fidelities),
        )

    def analyze_moves(
        self,
        mt: ir.Method,
        *,
        placement_strategy: PlacementStrategyABC,
    ) -> KernelMoveMetrics:
        move_mt = _logical_squin_to_move(
            mt,
            layout_heuristic=logical_layout.LogicalLayoutHeuristic(),
            placement_strategy=placement_strategy,
        )
        move_event_count, moved_lane_count = _count_move_events_and_lanes(move_mt)
        return KernelMoveMetrics(
            approx_lane_parallelism=_compute_approx_lane_parallelism(
                move_event_count, moved_lane_count
            ),
            moved_lane_count=moved_lane_count,
        )

    def analyze_move_time(
        self,
        mt: ir.Method,
        *,
        placement_strategy: PlacementStrategyABC,
        flair_amplitude_delta: float = 1.0,
    ) -> KernelMoveTimeMetrics:
        move_mt = _logical_squin_to_move(
            mt,
            layout_heuristic=logical_layout.LogicalLayoutHeuristic(),
            placement_strategy=placement_strategy,
        )
        return self.analyze_move_time_from_move_ir(
            move_mt,
            flair_amplitude_delta=flair_amplitude_delta,
        )

    # --- Low-level analysis methods ---

    def analyze_move_time_from_move_ir(
        self,
        move_mt: ir.Method,
        flair_amplitude_delta: float = 1.0,
    ) -> KernelMoveTimeMetrics:
        mc = self.move_calc
        timing_model = "flair_extracted_const_jerk"
        events: list[MoveTimeEvent] = []
        for event_index, stmt in enumerate(move_mt.callable_region.walk()):
            if not isinstance(stmt, move.Move):
                continue

            lane_durations_us: list[float] = []
            lane_segment_distances_um: list[list[float]] = []
            lane_segment_durations_us: list[list[float]] = []
            lane_pick_times_us: list[float] = []
            lane_drop_times_us: list[float] = []

            for lane in stmt.lanes:
                path = self.arch_spec.get_path(lane)
                segment_distances_um = list(mc.path_segment_distances_um(path))
                segment_durations_us = [
                    mc.motion_model.const_jerk_min_duration_us(d)
                    for d in segment_distances_um
                ]
                normalized_amp = abs(float(flair_amplitude_delta))
                ramp_time_us = normalized_amp / mc.motion_model.max_ramp_us
                lane_duration_us = (
                    ramp_time_us + sum(segment_durations_us) + ramp_time_us
                )

                lane_durations_us.append(lane_duration_us)
                lane_segment_distances_um.append(segment_distances_um)
                lane_segment_durations_us.append(segment_durations_us)
                lane_pick_times_us.append(ramp_time_us)
                lane_drop_times_us.append(ramp_time_us)

            event_duration_us = _compute_event_duration_us(lane_durations_us)
            if len(lane_durations_us) == 0:
                continue

            rep_index = max(
                range(len(lane_durations_us)), key=lane_durations_us.__getitem__
            )
            rep_lane = stmt.lanes[rep_index]
            events.append(
                MoveTimeEvent(
                    event_index=event_index,
                    lane_count=len(stmt.lanes),
                    move_type=rep_lane.move_type.name,
                    bus_id=rep_lane.bus_id,
                    direction=rep_lane.direction.name,
                    lane_durations_us=lane_durations_us,
                    event_duration_us=event_duration_us,
                    segment_distances_um=lane_segment_distances_um[rep_index],
                    segment_durations_us=lane_segment_durations_us[rep_index],
                    pick_time_us=lane_pick_times_us[rep_index],
                    drop_time_us=lane_drop_times_us[rep_index],
                    timing_model=timing_model,
                )
            )

        total_move_time_us = sum(event.event_duration_us for event in events)
        return KernelMoveTimeMetrics(
            total_move_time_us=total_move_time_us,
            events=events,
            timing_model=timing_model,
        )

    def analyze_per_cz_motion(
        self,
        move_mt: ir.Method,
    ) -> tuple[float, float]:
        """Average hops and traveled distance per moving qubit per CZ episode.

        Raises:
            MoveValidationError: If any move statement cannot execute
                against the atom state it is applied to.
        """
        initial_layout = _infer_initial_qubit_layout(move_mt)
        if initial_layout is None or len(initial_layout) == 0:
            return 0.0, 0.0

        state = AtomStateData.new(initial_layout)

        per_cz_hops: list[float] = []
        per_cz_distance_um: list[float] = []
        episode_stats: dict[int, tuple[int, float]] = {}

        for stmt in move_mt.callable_region.walk():
            if isinstance(stmt, move.Move):
                # Delegate move semantics to the canonical execution model:
                # ``validate_moves`` rejects a group that cannot execute
                # (destination held by an atom that does not move in the
                # same group, or two lanes contesting one destination), and
                # ``apply_validated`` commits every lane simultaneously
                # against the pre-move occupancy. ``prev_lanes`` is exactly
                # the set of atoms that moved in this step.
                state = state.apply_validated(
                    state.validate_moves(stmt.lanes, self.arch_spec)
                )
                for qubit_id, lane in state.prev_lanes.items():
                    hop_count, distance_um = episode_stats.get(qubit_id, (0, 0.0))
                    episode_stats[qubit_id] = (
                        hop_count + 1,
                        distance_um + self.move_calc.lane_distance_um(lane),
                    )
                continue

            if isinstance(stmt, move.CZ):
                if len(episode_stats) > 0:
                    for hop_count, distance_um in episode_stats.values():
                        per_cz_hops.append(float(hop_count))
                        per_cz_distance_um.append(distance_um)
                episode_stats = {}

        if len(per_cz_hops) == 0:
            return 0.0, 0.0
        return (
            sum(per_cz_hops) / len(per_cz_hops),
            sum(per_cz_distance_um) / len(per_cz_distance_um),
        )


def _collapse_range(fidelity: FidelityRange) -> float:
    # Use the conservative lower bound.
    return fidelity.min


def _product_fidelity(fidelities: list[float]) -> float:
    product = 1.0
    for fidelity in fidelities:
        product *= fidelity
    return product


def _count_move_events_and_lanes(move_mt: ir.Method) -> tuple[int, int]:
    move_event_count = 0
    moved_lane_count = 0

    for stmt in move_mt.callable_region.walk():
        if isinstance(stmt, move.Move):
            move_event_count += 1
            moved_lane_count += len(stmt.lanes)

    return move_event_count, moved_lane_count


def _compute_approx_lane_parallelism(
    move_event_count: int, moved_lane_count: int
) -> float:
    if move_event_count == 0:
        return 0.0
    return moved_lane_count / move_event_count


def _compute_event_duration_us(lane_durations_us: list[float]) -> float:
    if len(lane_durations_us) == 0:
        return 0.0
    return max(lane_durations_us)


def _infer_initial_qubit_layout(
    move_mt: ir.Method,
) -> dict[int, Any] | None:
    for stmt in move_mt.callable_region.walk():
        if isinstance(stmt, move.LogicalInitialize):
            return {
                qubit_id: location
                for qubit_id, location in enumerate(stmt.location_addresses)
            }
    return None
