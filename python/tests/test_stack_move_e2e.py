"""End-to-end: bytecode Program -> decode -> lower -> measure_lower."""

from bloqade.test_utils import assert_nodes
from kirin import ir, types
from kirin.dialects import func, ilist, py
from kirin.rewrite import Walk
from kirin.rewrite.dce import DeadCodeElimination

from bloqade.lanes.arch.gemini.logical import get_arch_spec
from bloqade.lanes.bytecode import Instruction, Program
from bloqade.lanes.bytecode._native import Direction, MoveType
from bloqade.lanes.bytecode.decode import load_program
from bloqade.lanes.bytecode.encoding import LaneAddress, LocationAddress, ZoneAddress
from bloqade.lanes.dialects import move
from bloqade.lanes.prelude import kernel
from bloqade.lanes.rewrite.measure_lower import MeasureLower
from bloqade.lanes.rewrite.stack_move2move import RewriteStackMoveToMove


def test_minimal_program_runs_end_to_end():
    """Bytecode Program -> stack_move IR -> multi-dialect IR with EndMeasure.

    Asserts the full expected block structure after both rewrites:
    move.Load, move.Fill (InitialFill lowers to Fill), move.EndMeasure,
    move.GetFutureResult*N (one per location yielded by the ArchSpec
    for zone 0), ilist.New (AwaitMeasure bundle), move.Store, func.Return.
    """
    prog = Program(
        version=(1, 0),
        instructions=[
            Instruction.const_loc(0, 0, 0),
            Instruction.initial_fill(1),
            Instruction.const_zone(0),
            Instruction.measure(1),
            Instruction.await_measure(),
            Instruction.return_(),
        ],
    )

    arch_spec = get_arch_spec()

    # Stage 1: decode bytecode -> stack_move IR.
    method = load_program(prog)

    # Stage 2: lower stack_move -> multi-dialect IR. Walk can operate
    # directly on the method's top-level Function statement — no need to
    # dig out the block.
    Walk(RewriteStackMoveToMove(arch_spec=arch_spec)).rewrite(method.code)

    # Stage 2b: DCE sweeps away stack_move.Const{Loc,Lane,Zone} stmts
    # left behind by stack_move2move. The rewrite lifts their attribute
    # values into downstream move.* attributes via ``_lift_attrs`` but
    # intentionally doesn't touch the defining statements — DCE removes
    # them once the consumer edges are gone.
    Walk(DeadCodeElimination()).rewrite(method.code)

    # The method's dialect group still points at the decoder's
    # stack_move+func group; AtomInterpreter needs the full move-pipeline
    # dialect group to dispatch against the lowered statements.
    method.dialects = kernel

    # Stage 3: measure_lower.
    rule = MeasureLower.from_method(method, arch_spec=arch_spec)
    Walk(rule).rewrite(method.code)

    # Assert the full block structure (types, order, and key attribute
    # values for the stateful-op sites).
    block = method.callable_region.blocks[0]
    stmts = list(block.stmts)

    expected_zone_locs = list(arch_spec.yield_zone_locations(ZoneAddress(0)))
    expected_types = (
        [move.Load, move.Fill, move.EndMeasure]
        + [move.GetFutureResult] * len(expected_zone_locs)
        + [ilist.New, move.Store, func.Return]
    )
    assert [
        type(s) for s in stmts
    ] == expected_types, (
        f"block structure mismatch; got {[type(s).__name__ for s in stmts]}"
    )

    fill = next(s for s in stmts if isinstance(s, move.Fill))
    assert fill.location_addresses == (LocationAddress(0, 0, 0),)

    end_measure = next(s for s in stmts if isinstance(s, move.EndMeasure))
    assert end_measure.zone_addresses == (ZoneAddress(0),)

    # GetFutureResults are ordered by ArchSpec iteration and all share
    # the same zone_address (zone 0).
    gfrs = [s for s in stmts if isinstance(s, move.GetFutureResult)]
    assert [g.location_address for g in gfrs] == expected_zone_locs
    assert all(g.zone_address == ZoneAddress(0) for g in gfrs)


def test_realistic_cz_sandwich_runs_end_to_end():
    """Realistic logical-arch kernel: fill 4 atoms, entangle pairs with
    CZ-sandwich patterns, measure, extract results at the original
    filled word_ids, return the extracted 4-element array.

    Program layout (bus IDs from the 19-bus Gemini logical spec):

    1. Initial fill: 4 atoms at zone 0, site 0, words 0/2/4/6 (atoms
       0/1/2/3 respectively).
    2. Move atom 0 word 0 -> word 3 (two single-lane ``move``
       instructions: bus 0 fwd 0->1, then bus 18 fwd 1->3 — lanes
       within one ``move`` execute simultaneously, so a multi-hop
       must be split across instructions).
    3. CZ on zone 0 (atom 0 at word 3 now pairs with atom 1 at word 2
       through entangling pair (2,3)).
    4. Move atom 0 back word 3 -> word 0 (two single-lane moves:
       bus 18 bwd 3->1, then bus 0 bwd 1->0).
    5. Move atoms 2 and 3 from words 4/6 -> words 1/3 (two single-lane
       moves: bus 10 fwd word4->word1, bus 11 fwd word6->word3 — a lane
       group must share one bus_id).
    6. CZ on zone 0.
    7. Move atoms 2 and 3 back from words 1/3 -> words 4/6 (again one
       move per bus).
    8. Measure zone 0.
    9. Await future; extract results at indices 0/2/4/6 (the original
       fill word_ids) and bundle into a new 1-D integer array.
    10. Return that array.
    """

    # ── Build the bytecode program ────────────────────────────────────
    instrs: list[Instruction] = [
        # 1. Fill 4 atoms at zone 0, site 0, words 0/2/4/6.
        Instruction.const_loc(0, 0, 0),
        Instruction.const_loc(0, 2, 0),
        Instruction.const_loc(0, 4, 0),
        Instruction.const_loc(0, 6, 0),
        Instruction.initial_fill(4),
        # 2. Move atom 0: word 0 -> word 1 (bus 0 fwd), then word 1 ->
        #    word 3 (bus 18 fwd). Two single-lane move instructions —
        #    lanes within one move execute simultaneously as one AOD
        #    operation, so a multi-hop must be split.
        Instruction.const_lane(MoveType.WORD, 0, 0, 0, 0, Direction.FORWARD),
        Instruction.move_(1),
        Instruction.const_lane(MoveType.WORD, 0, 1, 0, 18, Direction.FORWARD),
        Instruction.move_(1),
        # 3. CZ on zone 0.
        Instruction.const_zone(0),
        Instruction.cz(),
        # 4. Move atom 0 back: 3 -> 1 (bus 18 bwd with word_id=1), then
        #    1 -> 0 (bus 0 bwd with word_id=0). Split for the same reason.
        Instruction.const_lane(MoveType.WORD, 0, 1, 0, 18, Direction.BACKWARD),
        Instruction.move_(1),
        Instruction.const_lane(MoveType.WORD, 0, 0, 0, 0, Direction.BACKWARD),
        Instruction.move_(1),
        # 5. Move atoms 2 and 3: word 4 -> word 1 (bus 10 fwd), word 6 ->
        #    word 3 (bus 11 fwd). One move instruction per bus — a lane
        #    group must share a single bus_id.
        Instruction.const_lane(MoveType.WORD, 0, 4, 0, 10, Direction.FORWARD),
        Instruction.move_(1),
        Instruction.const_lane(MoveType.WORD, 0, 6, 0, 11, Direction.FORWARD),
        Instruction.move_(1),
        # 6. CZ on zone 0.
        Instruction.const_zone(0),
        Instruction.cz(),
        # 7. Move atoms 2 and 3 back: 1 -> 4 (bus 10 bwd), 3 -> 6 (bus 11
        #    bwd). Split per bus for the same reason.
        Instruction.const_lane(MoveType.WORD, 0, 4, 0, 10, Direction.BACKWARD),
        Instruction.move_(1),
        Instruction.const_lane(MoveType.WORD, 0, 6, 0, 11, Direction.BACKWARD),
        Instruction.move_(1),
        # 8. Measure zone 0.
        Instruction.const_zone(0),
        Instruction.measure(1),
        # 9. Await the future (consumes it, pushes the 1-D result array).
        Instruction.await_measure(),
        # 10. Extract results at the original fill word_ids (0, 2, 4, 6)
        #     and bundle into a new 1-D Int array. Stack discipline: park
        #     the array in local 0 and load a copy below each index, so
        #     the extracted elements stack up in order with nothing
        #     between them.
        Instruction.store("undef", 0),
        Instruction.load("undef", 0),
        Instruction.const_int(0),
        Instruction.get_item(1),
        Instruction.load("undef", 0),
        Instruction.const_int(2),
        Instruction.get_item(1),
        Instruction.load("undef", 0),
        Instruction.const_int(4),
        Instruction.get_item(1),
        Instruction.load("undef", 0),
        Instruction.const_int(6),
        Instruction.get_item(1),
        # new_array(type_tag=1 Int, dim0=4, dim1=0) — placeholder: no
        # dedicated MeasurementResult tag yet (see follow-up #547).
        Instruction.new_array(1, 4, 0),
        # 11. Return the 4-element result array.
        Instruction.return_(),
    ]

    arch_spec = get_arch_spec()

    # ── Run the full pipeline ─────────────────────────────────────────
    method = load_program(Program(version=(1, 0), instructions=instrs))
    Walk(RewriteStackMoveToMove(arch_spec=arch_spec)).rewrite(method.code)
    # DCE sweeps away stack_move.Const{Loc,Lane,Zone} stmts that were
    # left in place by stack_move2move — their attribute values have
    # been lifted into downstream move.* attributes and the SSAs have
    # no remaining uses.
    Walk(DeadCodeElimination()).rewrite(method.code)
    method.dialects = kernel
    Walk(MeasureLower.from_method(method, arch_spec=arch_spec)).rewrite(method.code)

    # ── Build the expected block by hand and compare structurally ────
    zone0 = ZoneAddress(0)

    def lane(word_id: int, bus_id: int, direction: Direction) -> LaneAddress:
        return LaneAddress(
            move_type=MoveType.WORD,
            word_id=word_id,
            site_id=0,
            bus_id=bus_id,
            direction=direction,
            zone_id=0,
        )

    # Atom 0's multi-hop is two single-lane moves per direction (lanes
    # within one move execute simultaneously, so hops cannot share one).
    atom_0_hop1 = (lane(word_id=0, bus_id=0, direction=Direction.FORWARD),)
    atom_0_hop2 = (lane(word_id=1, bus_id=18, direction=Direction.FORWARD),)
    atom_0_hop2_back = (lane(word_id=1, bus_id=18, direction=Direction.BACKWARD),)
    atom_0_hop1_back = (lane(word_id=0, bus_id=0, direction=Direction.BACKWARD),)
    # Atoms 2 and 3 travel on different buses (10 and 11), so each direction
    # is two single-lane moves — a lane group must share one bus_id.
    atom_2_forward = (lane(word_id=4, bus_id=10, direction=Direction.FORWARD),)
    atom_3_forward = (lane(word_id=6, bus_id=11, direction=Direction.FORWARD),)
    atom_2_backward = (lane(word_id=4, bus_id=10, direction=Direction.BACKWARD),)
    atom_3_backward = (lane(word_id=6, bus_id=11, direction=Direction.BACKWARD),)

    # State threading: each stateful op consumes the previous state and
    # produces the next one. ``current_state`` tracks the most recent
    # StateType SSA value as we build the expected block. Address
    # constants (ConstLoc/ConstLane/ConstZone) are *not* emitted in the
    # target IR — stack_move2move reads their values off the defining
    # statement via ``_lift_attrs`` and then a DCE pass removes the
    # orphaned stack_move.Const* stmts before we build the expected
    # block. ``measure_lower`` forwards the state from ``move4`` to the
    # trailing ``move.Store``.
    load = move.Load()
    fill = move.Fill(
        load.result,
        location_addresses=(
            LocationAddress(0, 0, 0),
            LocationAddress(2, 0, 0),
            LocationAddress(4, 0, 0),
            LocationAddress(6, 0, 0),
        ),
    )
    move1a = move.Move(fill.result, lanes=atom_0_hop1)
    move1b = move.Move(move1a.result, lanes=atom_0_hop2)
    cz1 = move.CZ(move1b.result, zone_address=zone0)
    move2a = move.Move(cz1.result, lanes=atom_0_hop2_back)
    move2b = move.Move(move2a.result, lanes=atom_0_hop1_back)
    move3a = move.Move(move2b.result, lanes=atom_2_forward)
    move3b = move.Move(move3a.result, lanes=atom_3_forward)
    cz2 = move.CZ(move3b.result, zone_address=zone0)
    move4a = move.Move(cz2.result, lanes=atom_2_backward)
    move4b = move.Move(move4a.result, lanes=atom_3_backward)
    end_measure = move.EndMeasure(current_state=move4b.result, zone_addresses=(zone0,))

    # AwaitMeasure expands to one move.GetFutureResult per location
    # yielded by the ArchSpec for zone 0, bundled into an ilist.New.
    zone_locs = list(arch_spec.yield_zone_locations(zone0))
    gfrs = [
        move.GetFutureResult(
            measurement_future=end_measure.result,
            zone_address=zone0,
            location_address=loc,
        )
        for loc in zone_locs
    ]
    await_bundle = ilist.New(values=tuple(g.result for g in gfrs))

    # Four get_item(1) instructions lower to py.Constant(idx) +
    # py.indexing.GetItem into the await bundle.
    idx0 = py.Constant(0)
    get0 = py.indexing.GetItem(obj=await_bundle.result, index=idx0.result)
    idx2 = py.Constant(2)
    get2 = py.indexing.GetItem(obj=await_bundle.result, index=idx2.result)
    idx4 = py.Constant(4)
    get4 = py.indexing.GetItem(obj=await_bundle.result, index=idx4.result)
    idx6 = py.Constant(6)
    get6 = py.indexing.GetItem(obj=await_bundle.result, index=idx6.result)

    # new_array(type_tag=1 Int, dim0=4, dim1=0) -> flat ilist.New of
    # the four extracted values.
    result_bundle = ilist.New(
        values=(get0.result, get2.result, get4.result, get6.result)
    )

    # rewrite_Block inserts the final move.Store before the terminator;
    # measure_lower forwarded move.Measure's state result to move4b's
    # state (i.e. the state just before the measurement), so Store
    # consumes move4b.result.
    store = move.Store(move4b.result)
    ret = func.Return(result_bundle.result)

    # The decoded method's entry block carries a single argument of
    # MethodType (the usual func.Function prelude); mirror it here so
    # structural equality matches the block args as well as the
    # statements.
    expected_block = ir.Block(
        [
            load,
            fill,
            move1a,
            move1b,
            cz1,
            move2a,
            move2b,
            move3a,
            move3b,
            cz2,
            move4a,
            move4b,
            end_measure,
            *gfrs,
            await_bundle,
            idx0,
            get0,
            idx2,
            get2,
            idx4,
            get4,
            idx6,
            get6,
            result_bundle,
            store,
            ret,
        ],
        argtypes=(types.MethodType,),
    )

    actual_block = method.callable_region.blocks[0]
    assert_nodes(actual_block, expected_block)
