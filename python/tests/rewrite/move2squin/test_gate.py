import math
from typing import Any

import pytest
from bloqade.test_utils import assert_nodes
from kirin import ir, rewrite
from kirin.analysis import forward
from kirin.dialects import func, ilist, py

from bloqade import qubit, squin, types as bloqade_types
from bloqade.lanes.analysis import atom
from bloqade.lanes.arch.gemini.logical import get_arch_spec
from bloqade.lanes.bytecode.encoding import LocationAddress, ZoneAddress
from bloqade.lanes.dialects import move
from bloqade.lanes.prelude import kernel
from bloqade.lanes.rewrite.move2squin import base, gates


@squin.kernel
def initialize(
    theta: ilist.IList[float, Any],
    phi: ilist.IList[float, Any],
    lam: ilist.IList[float, Any],
    qubits: ilist.IList[ilist.IList[bloqade_types.Qubit, Any], Any],
):
    return


def run_insert_qubits(test_kernel: ir.Method):

    arch_spec = get_arch_spec()

    atom_interp = atom.AtomInterpreter(kernel, arch_spec=arch_spec)

    frame, _ = atom_interp.run(test_kernel)
    rule = base.InsertQubits(atom_state_map=frame)
    rewrite.Walk(rule).rewrite(test_kernel.code)
    rewrite.Walk(
        gates.InsertGates(
            arch_spec=arch_spec,
            physical_ssa_values=rule.physical_ssa_values,
            move_exec_analysis=frame,
            initialize_kernel=initialize,
        )
    ).rewrite(test_kernel.code)


def test_gate_rewrite_cz():
    state = ir.TestValue()

    test_block = ir.Block(
        [gate_node := move.CZ(current_state=state, zone_address=ZoneAddress(0))]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    # CZ partners: word 0 ↔ word 1 (entangling pair within zone 0)
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            ctrl := ilist.New((zero,)),
            trgt := ilist.New((one,)),
            squin.gate.stmts.CZ(controls=ctrl.result, targets=trgt.result),
            gate_node,
        ]
    )

    assert_nodes(test_block, expected_block)


def test_gate_rewrite_global_rz():
    state = ir.TestValue()
    rotation_angle = ir.TestValue()
    test_block = ir.Block(
        [gate_node := move.GlobalRz(current_state=state, rotation_angle=rotation_angle)]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            const_zero := py.Constant(0.0),
            reg := ilist.New((zero, one)),
            squin.gate.stmts.U3(
                const_zero.result, rotation_angle, const_zero.result, reg.result
            ),
            gate_node,
        ]
    )

    assert_nodes(test_block, expected_block)


def test_gate_rewrite_global_r():
    state = ir.TestValue()
    rotation_angle = ir.TestValue()
    axis_angle = ir.TestValue()
    test_block = ir.Block(
        [
            gate_node := move.GlobalR(
                current_state=state,
                rotation_angle=rotation_angle,
                axis_angle=axis_angle,
            )
        ]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            const_quarter := py.Constant(0.25),
            phi := py.Sub(axis_angle, const_quarter.result),
            lam := py.Sub(const_quarter.result, axis_angle),
            reg := ilist.New((zero, one)),
            squin.gate.stmts.U3(rotation_angle, phi.result, lam.result, reg.result),
            move.GlobalR(
                current_state=state,
                rotation_angle=rotation_angle,
                axis_angle=axis_angle,
            ),
        ]
    )
    assert_nodes(test_block, expected_block)


def test_gate_rewrite_local_r():
    state = ir.TestValue()
    rotation_angle = ir.TestValue()
    axis_angle = ir.TestValue()
    test_block = ir.Block(
        [
            gate_node := move.LocalR(
                current_state=state,
                rotation_angle=rotation_angle,
                axis_angle=axis_angle,
                location_addresses=(
                    LocationAddress(0, 0),
                    LocationAddress(1, 0),
                ),
            )
        ]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            const_quarter := py.Constant(0.25),
            phi := py.Sub(axis_angle, const_quarter.result),
            lam := py.Sub(const_quarter.result, axis_angle),
            reg := ilist.New((zero, one)),
            squin.gate.stmts.U3(rotation_angle, phi.result, lam.result, reg.result),
            gate_node,
        ]
    )
    assert_nodes(test_block, expected_block)


def test_gate_rewrite_local_rz():
    state = ir.TestValue()
    rotation_angle = ir.TestValue()
    test_block = ir.Block(
        [
            gate_node := move.LocalRz(
                current_state=state,
                rotation_angle=rotation_angle,
                location_addresses=(
                    LocationAddress(0, 0),
                    LocationAddress(1, 0),
                ),
            )
        ]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            const_zero := py.Constant(0.0),
            reg := ilist.New((zero, one)),
            squin.gate.stmts.U3(
                const_zero.result, rotation_angle, const_zero.result, reg.result
            ),
            gate_node,
        ]
    )
    assert_nodes(test_block, expected_block)


def _rewrite_on_two_atoms(gate_node: move.LocalR | move.LocalRz):
    """Lower ``gate_node`` with atoms 0 and 1 at (0, 0) and (1, 0)."""
    test_block = ir.Block([gate_node])
    physical_ssa_values = {0: (zero := ir.TestValue()), 1: (one := ir.TestValue())}
    atom_state = atom.AtomState(
        atom.AtomStateData.new({0: LocationAddress(0, 0), 1: LocationAddress(1, 0)})
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )
    rule = gates.InsertGates(
        arch_spec=get_arch_spec(),
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)
    return test_block, zero, one


# (2, 0) holds no atom.
WITH_EMPTY_SITE = (LocationAddress(0, 0), LocationAddress(2, 0), LocationAddress(1, 0))


def test_gate_rewrite_local_r_acts_on_the_atoms_it_reaches():
    """A pulse on an empty site does nothing: the gate still acts on the
    occupied sites, rather than being dropped whole."""
    rotation_angle, axis_angle = ir.TestValue(), ir.TestValue()
    gate_node = move.LocalR(
        current_state=ir.TestValue(),
        rotation_angle=rotation_angle,
        axis_angle=axis_angle,
        location_addresses=WITH_EMPTY_SITE,
    )
    test_block, zero, one = _rewrite_on_two_atoms(gate_node)

    expected_block = ir.Block(
        [
            const_quarter := py.Constant(0.25),
            phi := py.Sub(axis_angle, const_quarter.result),
            lam := py.Sub(const_quarter.result, axis_angle),
            reg := ilist.New((zero, one)),
            squin.gate.stmts.U3(rotation_angle, phi.result, lam.result, reg.result),
            gate_node,
        ]
    )
    assert_nodes(test_block, expected_block)


def test_gate_rewrite_local_rz_acts_on_the_atoms_it_reaches():
    rotation_angle = ir.TestValue()
    gate_node = move.LocalRz(
        current_state=ir.TestValue(),
        rotation_angle=rotation_angle,
        location_addresses=WITH_EMPTY_SITE,
    )
    test_block, zero, one = _rewrite_on_two_atoms(gate_node)

    expected_block = ir.Block(
        [
            const_zero := py.Constant(0.0),
            reg := ilist.New((zero, one)),
            squin.gate.stmts.U3(
                const_zero.result, rotation_angle, const_zero.result, reg.result
            ),
            gate_node,
        ]
    )
    assert_nodes(test_block, expected_block)


def test_gate_rewrite_local_r_on_empty_sites_only_emits_nothing():
    gate_node = move.LocalR(
        current_state=ir.TestValue(),
        rotation_angle=ir.TestValue(),
        axis_angle=ir.TestValue(),
        location_addresses=(LocationAddress(2, 0), LocationAddress(3, 0)),
    )
    test_block, _, _ = _rewrite_on_two_atoms(gate_node)

    assert list(test_block.stmts) == [gate_node]


def test_gate_rewrite_logical_initialize():
    state = ir.TestValue()
    theta = ir.TestValue()
    phi = ir.TestValue()
    lam = ir.TestValue()
    test_block = ir.Block(
        [
            gate_node := move.LogicalInitialize(
                current_state=state,
                thetas=(theta, theta),
                phis=(phi, phi),
                lams=(lam, lam),
                location_addresses=(
                    LocationAddress(0, 0),
                    LocationAddress(1, 0),
                ),
            )
        ]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            zero_reg := ilist.New((zero,)),
            squin.gate.stmts.U3(theta, phi, lam, zero_reg.result),
            one_reg := ilist.New((one,)),
            squin.gate.stmts.U3(theta, phi, lam, one_reg.result),
            gate_node,
        ]
    )
    assert_nodes(test_block, expected_block)


def test_gate_rewrite_physical_initialize():
    state = ir.TestValue()
    theta = ir.TestValue()
    phi = ir.TestValue()
    lam = ir.TestValue()
    test_block = ir.Block(
        [
            gate_node := move.PhysicalInitialize(
                current_state=state,
                thetas=(theta, theta),
                phis=(phi, phi),
                lams=(lam, lam),
                location_addresses=(
                    (LocationAddress(0, 0),),
                    (LocationAddress(1, 0),),
                ),
            )
        ]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
        1: (one := ir.TestValue()),
    }
    arch_spec = get_arch_spec()
    atom_state = atom.AtomState(
        atom.AtomStateData.new(
            {
                0: LocationAddress(0, 0),
                1: LocationAddress(1, 0),
            }
        )
    )
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node, entries={gate_node.result: atom_state}
    )

    rule = gates.InsertGates(
        arch_spec=arch_spec,
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
        initialize_kernel=initialize,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            tau := py.Constant(math.tau),
            theta_rad_0 := py.Mult(tau.result, theta),
            phi_rad_0 := py.Mult(tau.result, phi),
            lam_rad_0 := py.Mult(tau.result, lam),
            zero_reg := ilist.New((zero,)),
            theta_rad_1 := py.Mult(tau.result, theta),
            phi_rad_1 := py.Mult(tau.result, phi),
            lam_rad_1 := py.Mult(tau.result, lam),
            one_reg := ilist.New((one,)),
            thetas_reg := ilist.New((theta_rad_0.result, theta_rad_1.result)),
            phis_reg := ilist.New((phi_rad_0.result, phi_rad_1.result)),
            lams_reg := ilist.New((lam_rad_0.result, lam_rad_1.result)),
            qubits_reg := ilist.New((zero_reg.result, one_reg.result)),
            func.Invoke(
                (
                    thetas_reg.result,
                    phis_reg.result,
                    lams_reg.result,
                    qubits_reg.result,
                ),
                callee=initialize,
            ),
            gate_node,
        ]
    )
    assert_nodes(test_block, expected_block)


def test_insert_measurements():

    future = ir.TestValue()
    test_block = ir.Block(
        [
            gate_node := move.GetFutureResult(
                future,
                zone_address=ZoneAddress(0),
                location_address=LocationAddress(0, 0),
            )
        ]
    )

    physical_ssa_values = {
        0: (zero := ir.TestValue()),
    }

    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        gate_node,
        entries={
            gate_node.result: atom.MeasureResult(
                measurement_id=0, qubit_id=0, location_address=LocationAddress(0, 0)
            )
        },
    )

    rule = gates.InsertMeasurements(
        physical_ssa_values=physical_ssa_values,  # type: ignore
        move_exec_analysis=frame,
    )
    rewrite.Walk(rule).rewrite(test_block)

    expected_block = ir.Block(
        [
            func.Invoke((zero,), callee=qubit.measure),
        ]
    )

    assert_nodes(test_block, expected_block)


def test_insert_measurements_batches_concrete_future_results_in_record_order():
    zone = ZoneAddress(0)
    first_location = LocationAddress(0, 0)
    second_location = LocationAddress(0, 1)
    empty_location = LocationAddress(0, 2)
    test_block = ir.Block(
        [
            future := move.EndMeasure(ir.TestValue(), zone_addresses=(zone,)),
            second_readout := move.GetFutureResult(
                future.result, zone_address=zone, location_address=second_location
            ),
            empty_readout := move.GetFutureResult(
                future.result, zone_address=zone, location_address=empty_location
            ),
            first_readout := move.GetFutureResult(
                future.result, zone_address=zone, location_address=first_location
            ),
        ]
    )
    first_qubit = ir.TestValue()
    second_qubit = ir.TestValue()
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        future,
        entries={
            first_readout.result: atom.MeasureResult(0, 0, first_location),
            second_readout.result: atom.MeasureResult(1, 1, second_location),
            empty_readout.result: atom.Bottom(),
        },
    )

    rewrite.Walk(
        gates.InsertMeasurements(
            physical_ssa_values={0: first_qubit, 1: second_qubit},
            move_exec_analysis=frame,
        )
    ).rewrite(test_block)

    measurements = [
        stmt for stmt in test_block.stmts if isinstance(stmt, qubit.stmts.Measure)
    ]
    assert len(measurements) == 1
    assert isinstance(measurements[0].qubits.owner, ilist.New)
    assert measurements[0].qubits.owner.values == (first_qubit, second_qubit)

    indexed_results = [
        stmt for stmt in test_block.stmts if isinstance(stmt, py.GetItem)
    ]
    assert len(indexed_results) == 2
    assert all(stmt.obj is measurements[0].result for stmt in indexed_results)
    indices = []
    for stmt in indexed_results:
        assert isinstance(stmt.index.owner, py.Constant)
        indices.append(stmt.index.owner.value.unwrap())
    assert indices == [1, 0]
    assert empty_readout in test_block.stmts


def test_insert_measurements_does_not_batch_a_future_with_other_uses():
    zone = ZoneAddress(0)
    location = LocationAddress(0, 0)
    future = move.EndMeasure(ir.TestValue(), zone_addresses=(zone,))
    readout = move.GetFutureResult(
        future.result, zone_address=zone, location_address=location
    )
    return_future = func.Return(future.result)
    ir.Block([future, readout, return_future])
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        future,
        entries={readout.result: atom.MeasureResult(0, 0, location)},
    )
    rule = gates.InsertMeasurements(
        physical_ssa_values={0: ir.TestValue()}, move_exec_analysis=frame
    )

    rule.batch_future_results(readout)

    assert rule.batched_results == {}


def test_insert_measurements_does_not_batch_one_readout():
    zone = ZoneAddress(0)
    location = LocationAddress(0, 0)
    future = move.EndMeasure(ir.TestValue(), zone_addresses=(zone,))
    readout = move.GetFutureResult(
        future.result, zone_address=zone, location_address=location
    )
    ir.Block([future, readout])
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        future,
        entries={readout.result: atom.MeasureResult(0, 0, location)},
    )
    rule = gates.InsertMeasurements(
        physical_ssa_values={0: ir.TestValue()}, move_exec_analysis=frame
    )

    rule.batch_future_results(readout)

    assert rule.batched_results == {}


@pytest.mark.parametrize(
    "record_ids,qubit_ids",
    [
        ((0, 2), (0, 1)),  # Noncontiguous measurement records.
        ((0, 1), (0, 0)),  # One qubit cannot supply two distinct readouts.
        ((0, 1), (0, 2)),  # Qubit 2 has no physical SSA value.
    ],
)
def test_insert_measurements_does_not_batch_invalid_readout_groups(
    record_ids: tuple[int, int], qubit_ids: tuple[int, int]
):
    zone = ZoneAddress(0)
    locations = (LocationAddress(0, 0), LocationAddress(0, 1))
    future = move.EndMeasure(ir.TestValue(), zone_addresses=(zone,))
    readouts = [
        move.GetFutureResult(
            future.result, zone_address=zone, location_address=location
        )
        for location in locations
    ]
    ir.Block([future, *readouts])
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        future,
        entries={
            readout.result: atom.MeasureResult(record_id, qubit_id, location)
            for readout, record_id, qubit_id, location in zip(
                readouts, record_ids, qubit_ids, locations, strict=True
            )
        },
    )
    rule = gates.InsertMeasurements(
        physical_ssa_values={0: ir.TestValue(), 1: ir.TestValue()},
        move_exec_analysis=frame,
    )

    rule.batch_future_results(readouts[0])

    assert rule.batched_results == {}


@pytest.mark.parametrize(
    "record_ids,qubit_ids",
    [
        ((0, 2, 3), (0, 1, 2)),  # Removing the first readout closes the record gap.
        ((0, 1, 2), (0, 0, 1)),  # Removing the first readout removes the duplicate.
    ],
)
def test_insert_measurements_failed_batch_is_not_retried(
    record_ids: tuple[int, int, int], qubit_ids: tuple[int, int, int]
):
    zone = ZoneAddress(0)
    future = move.EndMeasure(ir.TestValue(), zone_addresses=(zone,))
    locations = tuple(LocationAddress(0, index) for index in range(3))
    readouts = [
        move.GetFutureResult(
            future.result, zone_address=zone, location_address=location
        )
        for location in locations
    ]
    block = ir.Block([future, *readouts])
    physical_qubits: dict[int, ir.SSAValue] = {
        index: ir.TestValue() for index in range(3)
    }
    frame: forward.ForwardFrame[atom.MoveExecution] = forward.ForwardFrame(
        future,
        entries={
            readout.result: atom.MeasureResult(record_id, qubit_id, location)
            for readout, record_id, qubit_id, location in zip(
                readouts, record_ids, qubit_ids, locations, strict=True
            )
        },
    )
    rule = gates.InsertMeasurements(physical_qubits, frame)

    rewrite.Walk(rule).rewrite(block)

    assert not any(isinstance(stmt, qubit.stmts.Measure) for stmt in block.stmts)
    measurements = [stmt for stmt in block.stmts if isinstance(stmt, func.Invoke)]
    assert len(measurements) == 3
    assert all(stmt.callee is qubit.measure for stmt in measurements)
    assert [tuple(stmt.inputs) for stmt in measurements] == [
        (physical_qubits[qubit_id],) for qubit_id in qubit_ids
    ]
    assert rule.batched_results == {}
