"""Standard Kirin JSON round trips for Lanes address attributes and Move IR."""

import pytest
from bloqade.rewrite.passes import AggressiveUnroll
from kirin import ir
from kirin.prelude import structural_no_opt
from kirin.serialization import JSONSerializer
from kirin.serialization.base.deserializer import Deserializer
from kirin.serialization.base.serializer import Serializer
from kirin.serialization.core.serializationmodule import SerializationModule

from bloqade import squin
from bloqade.lanes.analysis import atom
from bloqade.lanes.analysis.atom._shot_remapping import ShotRemappingOk
from bloqade.lanes.arch.gemini.logical import get_arch_spec as get_logical_arch_spec
from bloqade.lanes.arch.gemini.physical import get_arch_spec as get_physical_arch_spec
from bloqade.lanes.bytecode.encoding import (
    Direction,
    LaneAddress,
    LocationAddress,
    MoveType,
    SiteLaneAddress,
    WordLaneAddress,
    ZoneAddress,
)
from bloqade.lanes.dialects import steane713
from bloqade.lanes.transform import LogicalPipeline, PhysicalPipeline


def roundtrip(value):
    serializer = JSONSerializer()
    unit = Serializer().serialize(value)
    payload = serializer.encode(SerializationModule(body=unit, version="1.0.0"))
    module = serializer.decode(payload)
    assert module.body is not None
    return Deserializer(dialect_group=structural_no_opt).deserialize(module.body)


@pytest.mark.parametrize(
    "address",
    [
        ZoneAddress(0),
        ZoneAddress(255),
        LocationAddress(0, 0, 0),
        LocationAddress(37, 15, 2),
        LocationAddress(65535, 65535, 255),
    ]
    + [
        LaneAddress(move_type, 37, 5, 2, direction, 3)
        for move_type in (MoveType.SITE, MoveType.WORD, MoveType.ZONE)
        for direction in (Direction.FORWARD, Direction.BACKWARD)
    ]
    + [
        cls(37, 5, 2, direction, 3)
        for cls in (SiteLaneAddress, WordLaneAddress)
        for direction in (Direction.FORWARD, Direction.BACKWARD)
    ],
)
def test_address_roundtrip_preserves_type_value_hash_and_kirin_type(address):
    restored = roundtrip(address)
    assert type(restored) is type(address)
    assert restored == address
    assert restored.encode() == address.encode()
    assert hash(restored) == hash(address)
    assert restored.type == address.type
    assert restored.unwrap() is restored
    wrapped = roundtrip(ir.PyAttr(address))
    assert type(wrapped.unwrap()) is type(address)
    assert wrapped.unwrap() == address


def test_addresses_nested_in_tuples_and_collections():
    value = ir.PyAttr(
        {
            "locations": ((LocationAddress(1, 2),), (LocationAddress(4, 5, 1),)),
            "lanes": [SiteLaneAddress(2, 1, 0), WordLaneAddress(1, 2, 0)],
            "zones": (ZoneAddress(0), ZoneAddress(1)),
        }
    )
    assert roundtrip(value).unwrap() == value.unwrap()


@pytest.mark.parametrize(
    "field,value",
    [
        ("move_type", "INVALID"),
        ("direction", "INVALID"),
        ("word_id", True),
        ("zone_id", "0"),
    ],
)
def test_invalid_lane_payload_rejected(field, value):
    serializer = Serializer()
    unit = LaneAddress(MoveType.SITE, 0, 1, 2).serialize(serializer)
    unit.data[field] = serializer.serialize(value)
    with pytest.raises((TypeError, ValueError)):
        LaneAddress.deserialize(unit, Deserializer(dialect_group=structural_no_opt))


def test_fixed_lane_rejects_conflicting_move_type():
    serializer = Serializer()
    unit = SiteLaneAddress(0, 1, 2).serialize(serializer)
    unit.data["move_type"] = serializer.serialize("WORD")
    with pytest.raises(ValueError, match="does not match"):
        SiteLaneAddress.deserialize(unit, Deserializer(dialect_group=structural_no_opt))


# --- compiled Move programs --------------------------------------------------
#
# Whole methods, not just bare attributes: kirin's method and attribute
# serialization is rewritten from time to time (0.23 dropped
# SerializationModule.symbol_table, required codec_version, and changed how
# PyAttr and methods are encoded), and a compiled program is what a saved
# artifact actually holds.


def _method_roundtrip(program: ir.Method) -> ir.Method:
    serializer = JSONSerializer()
    payload = serializer.encode(program.dialects.encode(program, version="1.0.0"))
    restored = program.dialects.decode(serializer.decode(payload))
    restored.verify()
    return restored


def _attributes(program: ir.Method) -> list[tuple[str, str, type, object]]:
    return [
        (stmt.name, key, type(attr), getattr(attr, "data", attr))
        for stmt in program.callable_region.walk()
        for key, attr in stmt.attributes.items()
    ]


def _leaves(value):
    if isinstance(value, (tuple, list, frozenset)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _assert_carries_addresses(attributes) -> None:
    """Most addresses sit inside tuples (``move.lanes``, ``fill``'s locations),
    so look at the leaves: an equality check on attributes without addresses
    would not exercise the custom encoders at all."""
    kinds = {type(leaf) for *_, data in attributes for leaf in _leaves(data)}
    assert any(issubclass(kind, LaneAddress) for kind in kinds)
    assert any(issubclass(kind, LocationAddress) for kind in kinds)


def test_compiled_physical_move_program_roundtrip():
    @squin.kernel
    def bell():
        q = squin.qalloc(2)
        squin.h(q[0])
        squin.cx(q[0], q[1])
        return squin.broadcast.measure(q)

    program = PhysicalPipeline().emit(bell, no_raise=False)
    restored = _method_roundtrip(program)

    # print_str compares nested regions and result types, which
    # is_structurally_equal skips.
    assert restored.print_str() == program.print_str()
    attributes = _attributes(program)
    _assert_carries_addresses(attributes)
    assert _attributes(restored) == attributes

    arch_spec = get_physical_arch_spec()
    before = atom.AtomInterpreter(
        program.dialects, arch_spec=arch_spec
    ).get_shot_remapping(program)
    after = atom.AtomInterpreter(
        restored.dialects, arch_spec=arch_spec
    ).get_shot_remapping(restored)
    assert isinstance(before, ShotRemappingOk)
    assert after == before


@pytest.mark.parametrize("simulation", [True, False])
def test_compiled_logical_move_program_roundtrip(simulation: bool):
    @squin.kernel.add(steane713)
    def bell():
        q = squin.qalloc(2)
        squin.h(q[0])
        squin.cx(q[0], q[1])
        return steane713.terminal_measure(q)

    AggressiveUnroll(bell.dialects).fixpoint(bell)
    program = LogicalPipeline(
        get_logical_arch_spec(), transversal_rewrite=True, simulation=simulation
    ).emit(bell, no_raise=False)
    restored = _method_roundtrip(program)

    # No shot-remapping check here: get_shot_remapping does not apply to logical
    # move programs (it returns ShotRemappingErr for them).
    assert restored.print_str() == program.print_str()
    attributes = _attributes(program)
    _assert_carries_addresses(attributes)
    assert _attributes(restored) == attributes
