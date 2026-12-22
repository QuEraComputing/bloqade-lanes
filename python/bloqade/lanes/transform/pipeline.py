from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from kirin import passes, rewrite
from kirin.ir.method import Method

from bloqade.lanes.analysis import layout, placement
from bloqade.lanes.analysis.phase_frame import FrameConflictPolicy, SplitConflicts
from bloqade.lanes.arch.gemini.logical import get_arch_spec as get_logical_arch_spec
from bloqade.lanes.arch.gemini.logical.upstream import steane7_transversal_map
from bloqade.lanes.arch.gemini.physical import get_arch_spec as get_physical_arch_spec
from bloqade.lanes.arch.spec import ArchSpec
from bloqade.lanes.heuristics.logical.layout import LogicalLayoutHeuristic
from bloqade.lanes.heuristics.physical.layout import (
    PhysicalLayoutHeuristicGraphPartitionCenterOut,
)
from bloqade.lanes.heuristics.physical.movement import make_physical_placement_strategy
from bloqade.lanes.passes import SequentialPlacePass, TransversalRewritePass
from bloqade.lanes.rewrite.eliminate_local_rz import EliminateLocalRz
from bloqade.lanes.rewrite.remove_debug import RemoveDebugStatements
from bloqade.lanes.transform.native_to_place import (
    LogicalNativeToPlace,
    PhysicalNativeToPlace,
)
from bloqade.lanes.transform.place_to_move import PlaceToMove


def transversal_rewrites(mt: Method, rewrite_logical_initialize: bool = True) -> Method:
    """Apply transversal rewrite rules to a squin method.

    Expands logical operations into their transversal (physical qubit) equivalents
    using the Steane [[7,1,3]] transversal map. The method is rewritten in place.

    Args:
        mt (Method): The squin method to rewrite.
        rewrite_logical_initialize (bool): Whether to rewrite the logical initialize statements.

    Returns:
        Method: The rewritten method (same object, mutated in place).

    """
    TransversalRewritePass(
        mt.dialects,
        transversal_location_map=steane7_transversal_map,
        rewrite_logical_initialize=rewrite_logical_initialize,
    )(mt)

    return mt


@dataclass
class PhysicalPipeline:
    """Compile a physical squin kernel to the move dialect.

    Qubits are lowered to place.NewPinnedQubit; no logical initialization
    sequence is inserted.  Validates (post-unroll) that the kernel has exactly
    one terminal measure covering all allocated qubits, and that no statement
    the no-cloning analysis covers names the same qubit twice.

    ``EliminateLocalRz`` commutes every Z rotation into the axis of a later
    ``R`` and drops what is left at measurement. ``frame_conflict_policy``
    decides what happens to an ``R`` whose atoms carry different phases. The
    default, ``SplitConflicts``, splits it, and the emitted program then has no
    ``LocalRz`` or ``GlobalRz``. ``DrainConflicts`` instead re-emits the
    conflicting phases as ``LocalRz`` before the gate.

    ``arch_spec`` is the single source of truth: when ``layout_heuristic`` or
    ``placement_strategy`` are ``None`` (the default), they are constructed in
    ``emit`` using ``self.arch_spec``, guaranteeing consistency.  Pass explicit
    instances only when you need a fully custom heuristic or strategy; in that
    case the caller is responsible for arch-spec consistency.
    """

    arch_spec: ArchSpec = field(default_factory=get_physical_arch_spec)
    layout_heuristic: layout.LayoutHeuristicABC | None = None
    placement_strategy: placement.PlacementStrategyABC | None = None
    place_opt_type: type[passes.Pass] = field(default=SequentialPlacePass)
    use_code_blocks: bool = True
    """Honor ``code_block.register`` (see ``PhysicalNativeToPlace``)."""
    slots: list[list[tuple[int, int, int]]] | None = None
    """Code-block slots, each containing ordered (zone, row, col) coordinates."""
    frame_conflict_policy: FrameConflictPolicy = field(default_factory=SplitConflicts)

    @property
    def resolved_layout_heuristic(self) -> layout.LayoutHeuristicABC:
        """Return the active layout heuristic, constructing it from ``arch_spec`` if unset.

        Emits a warning if an explicit heuristic is set whose ``arch_spec``
        differs from the pipeline's ``arch_spec``.
        """
        if self.layout_heuristic is None:
            return PhysicalLayoutHeuristicGraphPartitionCenterOut(
                arch_spec=self.arch_spec
            )
        if self.layout_heuristic.arch_spec != self.arch_spec:
            warnings.warn(
                "PhysicalPipeline.layout_heuristic was constructed with a different "
                "arch_spec than the pipeline. Initial qubit layout may not match the "
                "pipeline architecture. Leave layout_heuristic=None to have it built "
                "automatically from arch_spec.",
                stacklevel=2,
            )
        return self.layout_heuristic

    @property
    def resolved_placement_strategy(self) -> placement.PlacementStrategyABC:
        """Return the active placement strategy, constructing it from ``arch_spec`` if unset.

        Emits a warning if an explicit strategy is set whose ``arch_spec``
        differs from the pipeline's ``arch_spec``.
        """
        if self.placement_strategy is None:
            return make_physical_placement_strategy(arch_spec=self.arch_spec)
        if self.placement_strategy.arch_spec != self.arch_spec:
            warnings.warn(
                "PhysicalPipeline.placement_strategy was constructed with a different "
                "arch_spec than the pipeline. Compiled moves may not match the pipeline "
                "architecture. Leave placement_strategy=None to have it built automatically "
                "from arch_spec, or pass arch_spec= explicitly to "
                "make_physical_placement_strategy().",
                stacklevel=2,
            )
        return self.placement_strategy

    def emit(self, mt: Method, no_raise: bool = True) -> Method:
        out = PhysicalNativeToPlace(
            arch_spec=self.arch_spec,
            use_code_blocks=self.use_code_blocks,
            slots=self.slots,
        ).emit(mt, no_raise=no_raise)
        # Source kernels may contain debug.Info, but no placement strategy
        # should carry those statements into the move program.
        rewrite.Walk(RemoveDebugStatements()).rewrite(out.code)
        self.place_opt_type(out.dialects, no_raise=no_raise)(out)

        out = PlaceToMove(
            layout_heuristic=self.resolved_layout_heuristic,
            placement_strategy=self.resolved_placement_strategy,
            insert_initialize=False,
        ).emit(out, no_raise=no_raise)

        EliminateLocalRz(
            out.dialects,
            arch_spec=self.arch_spec,
            policy=self.frame_conflict_policy,
            no_raise=no_raise,
        )(out)

        return out


@dataclass
class LogicalPipeline:
    """Compile a logical squin kernel to the move dialect.

    Includes Clifford/measurement/no-cloning validation and the full logical
    initialization sequence (InsertInitialize for LogicalQubits).

    ``arch_spec`` is the single source of truth: when ``layout_heuristic`` or
    ``placement_strategy`` are ``None`` (the default), they are constructed in
    ``emit`` using ``self.arch_spec``, guaranteeing consistency.  Pass explicit
    instances only when you need a fully custom heuristic or strategy; in that
    case the caller is responsible for arch-spec consistency.

    The default placement strategy is the one ``PhysicalPipeline`` uses
    (:func:`~bloqade.lanes.heuristics.physical.movement.make_physical_placement_strategy`),
    built on ``arch_spec``. To get the previous default, build it on the same
    spec you give the pipeline (``LogicalPlacementStrategyNoHome()`` alone uses
    the bundled logical spec, so a custom ``arch_spec`` would not match)::

        LogicalPipeline(
            arch_spec=spec,
            placement_strategy=PalindromePlacementStrategy(
                inner=LogicalPlacementStrategyNoHome(arch_spec=spec)
            ),
        )

    For exhaustive Gemini Logical initial placement, opt in with
    ``LogicalPipeline(layout_heuristic=LogicalLayoutHeuristicMinMoveTime())``.
    This minimizes a greedy estimate of transport time, including pickup/drop
    and palindrome returns, using minimum-time paths and legal parallel batches;
    it may take substantially longer than the default greedy layout.

    ``EliminateLocalRz`` commutes every Z rotation into the axis of a later
    ``R``. With ``transversal_rewrite`` it runs on the physical program, so it
    also absorbs the STAR gadget's ``LocalRz`` on part of a block.
    ``frame_conflict_policy`` decides what happens to an ``R`` whose atoms then
    carry different phases. The default, ``SplitConflicts``, splits it, and the
    emitted program then has no ``LocalRz`` or ``GlobalRz``.
    ``DrainConflicts`` instead re-emits the conflicting phases as ``LocalRz``
    before the gate.
    """

    arch_spec: ArchSpec = field(default_factory=get_logical_arch_spec)
    layout_heuristic: layout.LayoutHeuristicABC | None = None
    placement_strategy: placement.PlacementStrategyABC | None = None
    place_opt_type: type[passes.Pass] = field(default=SequentialPlacePass)
    transversal_rewrite: bool = False
    simulation: bool = True
    frame_conflict_policy: FrameConflictPolicy = field(default_factory=SplitConflicts)

    @property
    def resolved_layout_heuristic(self) -> layout.LayoutHeuristicABC:
        """Return the active layout heuristic, constructing it from ``arch_spec`` if unset.

        Emits a warning if an explicit heuristic is set whose ``arch_spec``
        differs from the pipeline's ``arch_spec``.
        """
        if self.layout_heuristic is None:
            return LogicalLayoutHeuristic(arch_spec=self.arch_spec)
        if self.layout_heuristic.arch_spec != self.arch_spec:
            warnings.warn(
                "LogicalPipeline.layout_heuristic was constructed with a different "
                "arch_spec than the pipeline. Initial qubit layout may not match the "
                "pipeline architecture. Leave layout_heuristic=None to have it built "
                "automatically from arch_spec.",
                stacklevel=2,
            )
        return self.layout_heuristic

    @property
    def resolved_placement_strategy(self) -> placement.PlacementStrategyABC:
        """Return the active placement strategy, constructing it from ``arch_spec`` if unset.

        Emits a warning if an explicit strategy is set whose ``arch_spec``
        differs from the pipeline's ``arch_spec``.
        """
        if self.placement_strategy is None:
            # The same factory as PhysicalPipeline: NoHome under palindrome,
            # backed by the Rust solver. Nothing in it is specific to the
            # physical spec, and its CZ phase compares several mover choices
            # by routed depth where LogicalPlacementStrategyNoHome applies one
            # fixed rule per pair.
            return make_physical_placement_strategy(arch_spec=self.arch_spec)
        if self.placement_strategy.arch_spec != self.arch_spec:
            warnings.warn(
                "LogicalPipeline.placement_strategy was constructed with a different "
                "arch_spec than the pipeline. Compiled moves may not match the pipeline "
                "architecture. Leave placement_strategy=None to have it built automatically "
                "from arch_spec, or construct the strategy with the same arch_spec instance.",
                stacklevel=2,
            )
        return self.placement_strategy

    def emit(self, mt: Method, no_raise: bool = True) -> Method:
        out = LogicalNativeToPlace(
            arch_spec=self.arch_spec, transversal_rewrite=self.transversal_rewrite
        ).emit(mt, no_raise=no_raise)
        self.place_opt_type(out.dialects, no_raise=no_raise)(out)

        out = PlaceToMove(
            layout_heuristic=self.resolved_layout_heuristic,
            placement_strategy=self.resolved_placement_strategy,
            insert_initialize=True,
        ).emit(out, no_raise=no_raise)

        rz_arch_spec = self.arch_spec
        if self.transversal_rewrite:
            # If running this compilation for simulation purposes we
            # need to rewrite the logical initialize statement
            transversal_rewrites(out, rewrite_logical_initialize=self.simulation)
            # The program is now physically addressed. The transversal map is
            # the Gemini Steane expansion, so its address space is the Gemini
            # physical spec's.
            rz_arch_spec = get_physical_arch_spec()

        EliminateLocalRz(
            out.dialects,
            arch_spec=rz_arch_spec,
            policy=self.frame_conflict_policy,
            no_raise=no_raise,
        )(out)

        return out
