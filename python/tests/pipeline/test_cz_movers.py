from bloqade.pyqrack.device import StackMemorySimulator
from kirin.dialects import ilist

from bloqade import squin
from bloqade.lanes.analysis.atom import AtomStateData
from bloqade.lanes.dialects import arch, move
from bloqade.lanes.heuristics.physical import make_physical_placement_strategy
from bloqade.lanes.transform import MoveToSquinPhysical, PhysicalPipeline


def test_cz_pairs_share_a_site_bus_and_retrace_their_moves():
    """Moving both controls would use the same site bus in opposite directions."""

    @squin.kernel.add(arch)
    def circuit():
        a = arch.new_at(0, 0, 1)
        b = arch.new_at(0, 0, 3)
        c = arch.new_at(0, 4, 7)
        d = arch.new_at(0, 4, 5)
        # Only the first CZ should flip its target in the X basis.
        squin.x(a)
        squin.h(b)
        squin.h(d)
        squin.broadcast.cz(ilist.IList([a, c]), ilist.IList([b, d]))
        squin.h(b)
        squin.h(d)
        return squin.broadcast.measure(ilist.IList([a, b, c, d]))

    strategy = make_physical_placement_strategy(strategy="cascade")
    kernel = PhysicalPipeline(placement_strategy=strategy).emit(circuit, no_raise=False)
    spec = strategy.arch_spec
    fill, first, second, pulse, back_second, back_first = [
        stmt
        for stmt in kernel.callable_region.walk()
        if isinstance(stmt, (move.Fill, move.Move, move.CZ))
    ]
    assert isinstance(fill, move.Fill)
    assert isinstance(pulse, move.CZ)
    initial = state = AtomStateData.new(list(fill.location_addresses))
    for outbound, inbound in [(first, back_first), (second, back_second)]:
        assert isinstance(outbound, move.Move) and isinstance(inbound, move.Move)
        assert inbound.lanes == tuple(
            lane.reverse() for lane in reversed(outbound.lanes)
        )
    for step in (first, second, back_second, back_first):
        assert isinstance(step, move.Move)
        assert not spec.check_lane_group(step.lanes)
        state = state.apply_validated(state.validate_moves(step.lanes, spec))
    assert state.qubit_to_locations == initial.qubit_to_locations

    compiled = MoveToSquinPhysical(spec).emit(kernel)
    assert list(StackMemorySimulator().run(compiled)) == [1, 1, 0, 0]
