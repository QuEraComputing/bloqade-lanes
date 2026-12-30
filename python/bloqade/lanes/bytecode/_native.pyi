"""Type stubs for the _native PyO3 extension module."""

from typing import Literal, Optional, final

from bloqade.lanes.bytecode.exceptions import (
    LaneGroupError,
    LocationGroupError,
)

# ── Enums ──

@final
class Direction:
    """Atom movement direction along a bus.

    Attributes:
        FORWARD: Movement from source to destination (value 0).
        BACKWARD: Movement from destination to source (value 1).
    """

    FORWARD: Direction
    BACKWARD: Direction
    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...

@final
class MoveType:
    """Type of bus used for an atom move operation.

    Attributes:
        SITE: Moves atoms between sites within a word (value 0).
        WORD: Moves atoms between words (value 1).
        ZONE: Moves atoms between zones (value 2).
    """

    SITE: MoveType
    WORD: MoveType
    ZONE: MoveType
    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...

# ── Address Types ──

@final
class LocationAddress:
    """Bit-packed atom location address (zone + word + site).

    Encodes ``zone_id`` (8 bits), ``word_id`` (16 bits), and
    ``site_id`` (16 bits) into a 64-bit word.

    Layout: ``[zone_id:8][word_id:16][site_id:16][pad:24]``

    Args:
        zone_id (int): Zone identifier (0..255).
        word_id (int): Word identifier (0..65535).
        site_id (int): Site identifier within the word (0..65535).
    """

    def __init__(self, zone_id: int, word_id: int, site_id: int) -> None: ...
    @property
    def zone_id(self) -> int:
        """Zone identifier."""
        ...

    @property
    def word_id(self) -> int:
        """Word identifier."""
        ...

    @property
    def site_id(self) -> int:
        """Site identifier within the word."""
        ...

    def encode(self) -> int:
        """Encode to a 64-bit packed integer.

        Returns:
            int: The 64-bit packed representation.
        """
        ...

    @staticmethod
    def decode(bits: int) -> LocationAddress:
        """Decode a 64-bit packed integer into a LocationAddress.

        Args:
            bits (int): The 64-bit packed representation.

        Returns:
            LocationAddress: The decoded address.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class LaneAddress:
    """Bit-packed lane address for atom move operations.

    Encodes direction (1 bit), move_type (2 bits), zone_id (8 bits),
    word_id (16 bits), site_id (16 bits), and bus_id (16 bits) across
    two 32-bit data words, returned as a combined 64-bit value.

    Layout:
        data0: ``[word_id:16][site_id:16]``
        data1: ``[dir:1][mt:2][zone_id:8][pad:5][bus_id:16]``

    Args:
        move_type (MoveType): SITE, WORD, or ZONE.
        zone_id (int): Zone identifier (0..255).
        word_id (int): Word identifier (0..65535).
        site_id (int): Site identifier within the word (0..65535).
        bus_id (int): Bus identifier (0..65535).
        direction (Direction): Forward or Backward. Default: Direction.FORWARD.
    """

    def __init__(
        self,
        move_type: MoveType,
        zone_id: int,
        word_id: int,
        site_id: int,
        bus_id: int,
        direction: Direction = ...,
    ) -> None: ...
    @property
    def direction(self) -> Direction:
        """Movement direction (FORWARD or BACKWARD)."""
        ...

    @property
    def move_type(self) -> MoveType:
        """Bus type (SITE, WORD, or ZONE)."""
        ...

    @property
    def zone_id(self) -> int:
        """Zone identifier."""
        ...

    @property
    def word_id(self) -> int:
        """Word identifier."""
        ...

    @property
    def site_id(self) -> int:
        """Site identifier within the word."""
        ...

    @property
    def bus_id(self) -> int:
        """Bus identifier."""
        ...

    def encode(self) -> int:
        """Encode to a 64-bit packed integer.

        Returns:
            int: The 64-bit packed representation (data0 | data1 << 32).
        """
        ...

    @staticmethod
    def decode(bits: int) -> LaneAddress:
        """Decode a 64-bit packed integer into a LaneAddress.

        Args:
            bits (int): The 64-bit packed representation.

        Returns:
            LaneAddress: The decoded address.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class ZoneAddress:
    """Bit-packed zone address.

    Encodes a zone identifier (8 bits) into a 32-bit value.

    Layout: ``[pad:24][zone_id:8]``

    Args:
        zone_id (int): Zone identifier (0..255).
    """

    def __init__(self, zone_id: int) -> None: ...
    @property
    def zone_id(self) -> int:
        """Zone identifier."""
        ...

    def encode(self) -> int:
        """Encode to a 32-bit packed integer.

        Returns:
            int: The 32-bit packed representation.
        """
        ...

    @staticmethod
    def decode(bits: int) -> ZoneAddress:
        """Decode a 32-bit packed integer into a ZoneAddress.

        Args:
            bits (int): The 32-bit packed representation.

        Returns:
            ZoneAddress: The decoded address.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

# ── Arch Spec Types ──

@final
class Grid:
    """Coordinate grid defining physical positions for atom sites.

    A grid defines positions via a start coordinate and spacing values.
    The x-coordinates are ``[x_start, x_start + x_spacing[0], ...]``
    (cumulative sum of spacings from the start). Same for y.

    Args:
        x_start (float): X-coordinate of the first grid point.
        y_start (float): Y-coordinate of the first grid point.
        x_spacing (list[float]): Spacing between consecutive x-coordinates.
        y_spacing (list[float]): Spacing between consecutive y-coordinates.
    """

    def __init__(
        self,
        x_start: float,
        y_start: float,
        x_spacing: list[float],
        y_spacing: list[float],
    ) -> None: ...
    @classmethod
    def from_positions(cls, x_positions: list[float], y_positions: list[float]) -> Grid:
        """Construct a Grid from explicit position arrays.

        The first element becomes the start value and consecutive differences
        become the spacing vector.

        Args:
            x_positions (list[float]): X-coordinates (at least one element).
            y_positions (list[float]): Y-coordinates (at least one element).

        Returns:
            Grid: The constructed grid.

        Raises:
            ValueError: If either list is empty, or contains a non-finite
                (NaN or Inf) coordinate.
        """
        ...

    @property
    def num_x(self) -> int:
        """Number of x-axis grid points (``len(x_spacing) + 1``)."""
        ...

    @property
    def num_y(self) -> int:
        """Number of y-axis grid points (``len(y_spacing) + 1``)."""
        ...

    @property
    def x_start(self) -> float:
        """X-coordinate of the first grid point."""
        ...

    @property
    def y_start(self) -> float:
        """Y-coordinate of the first grid point."""
        ...

    @property
    def x_spacing(self) -> list[float]:
        """Spacing between consecutive x-coordinates."""
        ...

    @property
    def y_spacing(self) -> list[float]:
        """Spacing between consecutive y-coordinates."""
        ...

    @property
    def x_positions(self) -> list[float]:
        """Computed x-axis coordinate values."""
        ...

    @property
    def y_positions(self) -> list[float]:
        """Computed y-axis coordinate values."""
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Word:
    """A group of atom sites that share a coordinate grid.

    Each word contains a fixed number of sites. Sites are positioned on the
    parent zone's grid via ``[x_idx, y_idx]`` index pairs.

    Args:
        sites (list[tuple[int, int]]): Site positions as ``(x_idx, y_idx)`` grid index pairs.

    Note: A word's identity is determined by its position in the ``ArchSpec.words`` list.
    """

    def __init__(self, sites: list[tuple[int, int]]) -> None: ...
    @property
    def sites(self) -> list[tuple[int, int]]:
        """Site positions as ``(x_idx, y_idx)`` grid index pairs."""
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class SiteBus:
    """A transport bus that maps source sites to destination sites within a zone.

    The ``src`` and ``dst`` lists are parallel arrays of site indices:
    ``src[i]`` maps to ``dst[i]``.

    Args:
        src (list[int]): Source site indices.
        dst (list[int]): Destination site indices.
    """

    def __init__(self, src: list[int], dst: list[int]) -> None: ...
    @property
    def src(self) -> list[int]:
        """Source site indices."""
        ...

    @property
    def dst(self) -> list[int]:
        """Destination site indices."""
        ...

    def resolve_forward(self, src: int) -> Optional[int]:
        """Map a source site to its destination.

        Args:
            src (int): Source site index.

        Returns:
            int: The destination site index, or None if not found.
        """
        ...

    def resolve_backward(self, dst: int) -> Optional[int]:
        """Map a destination site back to its source.

        Args:
            dst (int): Destination site index.

        Returns:
            int: The source site index, or None if not found.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class WordBus:
    """A transport bus that maps source words to destination words within a zone.

    The ``src`` and ``dst`` lists are parallel arrays of word indices:
    ``src[i]`` maps to ``dst[i]``.

    A word bus may also change the site index. ``site_map`` relabels sites the
    same way on every word pair of the bus: an atom at ``(src[i], s)`` lands on
    ``(dst[i], site_map.resolve_forward(s))``. Without a site map, every site in
    the zone's ``sites_with_word_buses`` maps to itself. The site map obeys the
    same well-formedness rules as a site bus (unique sources, unique
    destinations, acyclic), and every site it touches must be listed in the
    zone's ``sites_with_word_buses``.

    Args:
        src (list[int]): Source word indices.
        dst (list[int]): Destination word indices.
        site_map (Optional[SiteBus]): Site relabelling applied on every word
            pair. Default = None (each atom keeps its site index).
    """

    def __init__(
        self, src: list[int], dst: list[int], site_map: Optional[SiteBus] = None
    ) -> None: ...
    @property
    def site_map(self) -> Optional[SiteBus]:
        """The site relabelling, or None when the bus keeps site indices."""
        ...

    def resolve_site_forward(self, src: int) -> Optional[int]:
        """Map a source site to the site it lands on.

        Identity when the bus has no site map.

        Args:
            src (int): Source site index.

        Returns:
            int: The destination site index, or None if ``src`` is not a source
                of the site map.
        """
        ...

    def resolve_site_backward(self, dst: int) -> Optional[int]:
        """Map a landing site back to its source site.

        Identity when the bus has no site map.

        Args:
            dst (int): Destination site index.

        Returns:
            int: The source site index, or None if ``dst`` is not a destination
                of the site map.
        """
        ...

    @property
    def src(self) -> list[int]:
        """Source word indices."""
        ...

    @property
    def dst(self) -> list[int]:
        """Destination word indices."""
        ...

    def resolve_forward(self, src: int) -> Optional[int]:
        """Map a source word to its destination.

        Args:
            src (int): Source word index.

        Returns:
            int: The destination word index, or None if not found.
        """
        ...

    def resolve_backward(self, dst: int) -> Optional[int]:
        """Map a destination word back to its source.

        Args:
            dst (int): Destination word index.

        Returns:
            int: The source word index, or None if not found.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class ZoneBus:
    """An inter-zone transport bus that maps source zone+word pairs to destinations.

    The ``src`` and ``dst`` lists are parallel arrays of ``(zone_id, word_id)``
    tuples: ``src[i]`` maps to ``dst[i]``.

    Args:
        src (list[tuple[int, int]]): Source ``(zone_id, word_id)`` pairs.
        dst (list[tuple[int, int]]): Destination ``(zone_id, word_id)`` pairs.
    """

    def __init__(
        self,
        src: list[tuple[int, int]],
        dst: list[tuple[int, int]],
    ) -> None: ...
    @property
    def src(self) -> list[tuple[int, int]]:
        """Source ``(zone_id, word_id)`` pairs."""
        ...

    @property
    def dst(self) -> list[tuple[int, int]]:
        """Destination ``(zone_id, word_id)`` pairs."""
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Zone:
    """A logical zone grouping words with a shared coordinate grid and buses.

    Each zone owns its grid and the site/word buses that operate within it.

    Args:
        grid (Grid): Coordinate grid for all words in this zone.
        site_buses (list[SiteBus]): Site buses within this zone.
        word_buses (list[WordBus]): Word buses within this zone.
        words_with_site_buses (list[int]): Word IDs with site-bus transport.
        sites_with_word_buses (list[int]): Site indices with word-bus transport.
        entangling_pairs (Optional[list[tuple[int, int]]]): Pairs of word IDs
            within this zone for CZ entangling gates. Default = None (no pairs).
    """

    def __init__(
        self,
        name: str,
        grid: Grid,
        site_buses: list[SiteBus],
        word_buses: list[WordBus],
        words_with_site_buses: list[int],
        sites_with_word_buses: list[int],
        entangling_pairs: Optional[list[tuple[int, int]]] = None,
    ) -> None: ...
    @property
    def name(self) -> str:
        """Human-readable zone name."""
        ...

    @property
    def grid(self) -> Grid:
        """Coordinate grid for this zone."""
        ...

    @property
    def site_buses(self) -> list[SiteBus]:
        """Site buses within this zone."""
        ...

    @property
    def word_buses(self) -> list[WordBus]:
        """Word buses within this zone."""
        ...

    @property
    def words_with_site_buses(self) -> list[int]:
        """Word IDs with site-bus transport capability."""
        ...

    @property
    def sites_with_word_buses(self) -> list[int]:
        """Site indices that participate in word-bus transport.

        These are the word-bus landing pads: every source or destination site
        of any word bus in the zone.
        """
        ...

    def word_bus_site_pairs(self, bus_id: int) -> list[tuple[int, int]]:
        """The ``(src_site, dst_site)`` pairs a word bus transports.

        The same pairs apply on every word pair of the bus: the bus's site map,
        or each ``sites_with_word_buses`` entry paired with itself when it has
        none. A word-bus lane's ``site_id`` is always one of the source sites.

        Args:
            bus_id (int): Index into ``word_buses``.

        Returns:
            list[tuple[int, int]]: The site pairs; empty for an unknown bus.
        """
        ...

    @property
    def entangling_pairs(self) -> list[tuple[int, int]]:
        """Pairs of word IDs within this zone for CZ entangling gates."""
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Mode:
    """A named operational mode for the device.

    Modes define subsets of zones and the bitstring ordering used for
    measurement results.

    Args:
        name (str): Human-readable mode name.
        zones (list[int]): Zone IDs active in this mode.
        bitstring_order (list[LocationAddress]): Bit-to-location mapping.
    """

    def __init__(
        self,
        name: str,
        zones: list[int],
        bitstring_order: list[LocationAddress],
    ) -> None: ...
    @property
    def name(self) -> str:
        """Human-readable mode name."""
        ...

    @property
    def zones(self) -> list[int]:
        """Zone IDs active in this mode."""
        ...

    @property
    def bitstring_order(self) -> list[LocationAddress]:
        """Bit-to-location mapping for measurement results."""
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class TransportPath:
    """A transport path for a lane, defined by waypoints.

    The lane is identified by a ``LaneAddress`` which encodes the direction,
    move type, zone, word, site, and bus.

    Args:
        lane (LaneAddress): Lane address identifying the transport lane.
        waypoints (list[tuple[float, float]]): Sequence of ``(x, y)`` coordinate waypoints.

    Note: In JSON, the lane is serialized as a 16-digit hex string (e.g. ``"0xC000000000000000"``).
    """

    def __init__(
        self,
        lane: LaneAddress,
        waypoints: list[tuple[float, float]],
    ) -> None: ...
    @property
    def lane(self) -> LaneAddress:
        """Decoded lane address."""
        ...

    @property
    def lane_encoded(self) -> int:
        """Raw encoded lane address as a 64-bit integer."""
        ...

    @property
    def waypoints(self) -> list[tuple[float, float]]:
        """Sequence of ``(x, y)`` coordinate waypoints."""
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class MotionModel:
    """Constant-jerk motion/timing model for AOD move durations.

    Owns the physical timing constants and the derived move-duration formula.
    Defaults to the FLAIR constants extracted from bloqade-flair; construct
    with explicit values to model a different motion profile. This is the
    single source of truth shared with the Rust move-search solver.

    Args:
        max_ramp_us (float): Maximum amplitude ramp rate (amplitude units per
            µs); the pick/drop ramp time is ``amplitude / max_ramp_us``.
            Defaults to the FLAIR value. Must be > 0.
        max_jerk_um_per_us3 (float): Maximum jerk in µm/µs³. Must be > 0.
        max_accel_um_per_us2 (float): Maximum acceleration in µm/µs². Must be > 0.

    Raises:
        ValueError: If any constant is non-finite or not strictly positive.
    """

    def __init__(
        self,
        max_ramp_us: float = ...,
        max_jerk_um_per_us3: float = ...,
        max_accel_um_per_us2: float = ...,
    ) -> None: ...
    @staticmethod
    def flair() -> MotionModel:
        """The FLAIR constant-jerk motion model (the default constants)."""
        ...

    @property
    def max_ramp_us(self) -> float:
        """Maximum amplitude ramp rate (amplitude units per µs)."""
        ...

    @property
    def max_jerk_um_per_us3(self) -> float:
        """Maximum jerk in µm/µs³."""
        ...

    @property
    def max_accel_um_per_us2(self) -> float:
        """Maximum acceleration in µm/µs²."""
        ...

    def const_jerk_min_duration_us(self, max_dist_um: float) -> float:
        """Minimum duration (µs) of a constant-jerk move over ``max_dist_um``.

        The sign of ``max_dist_um`` is ignored; a distance below ~1e-8 µm is
        treated as no move and returns ``0.0``.
        """
        ...

    def lane_duration_us(
        self,
        waypoints: list[tuple[float, float]],
        amplitude_delta: float = 1.0,
    ) -> float:
        """Lane duration (µs) over a waypoint path: ramp + Σ segments + ramp.

        The pick and drop ramps are always charged, so a path with fewer than
        two waypoints still costs ``2 * ramp`` rather than zero.
        ``amplitude_delta`` scales the ramp time; its sign is ignored.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...

@final
class ArchSpec:
    """Architecture specification for a quantum device.

    Describes the full hardware topology: words, zones (each owning a grid,
    intra-zone buses, and entangling pairs), inter-zone buses, operational
    modes, and device capabilities.

    Args:
        version (tuple[int, int]): Spec version as ``(major, minor)``.
        words (list[Word]): Word definitions.
        zones (list[Zone]): Zone definitions (each owns a grid, buses, and entangling pairs).
        zone_buses (list[ZoneBus]): Inter-zone word buses.
        modes (list[Mode]): Operational modes.
        paths (Optional[list[TransportPath]]): AOD transport paths, default = None.
        feed_forward (bool): Whether the device supports mid-circuit measurement. Default = False.
        atom_reloading (bool): Whether the device supports atom reloading. Default = False.
        blockade_radius (Optional[float]): Rydberg blockade radius (µm). When set, this
            indicates the radius associated with the architecture and is typically
            used to interpret entangling pairs. It is metadata; this constructor
            does not itself verify that the pairs match the radius. Default = None.
        aod_capacity (Optional[tuple[int, int]]): The largest AOD rectangle one shot
            may drive, as ``(x, y)`` tone counts: at most ``x`` distinct source
            columns and ``y`` distinct source rows. Both must be at least 1.
            Default = None, meaning unlimited.
    """

    def __init__(
        self,
        version: tuple[int, int],
        words: list[Word],
        zones: list[Zone],
        zone_buses: list[ZoneBus],
        modes: list[Mode],
        paths: Optional[list[TransportPath]] = None,
        feed_forward: bool = False,
        atom_reloading: bool = False,
        blockade_radius: Optional[float] = None,
        aod_capacity: Optional[tuple[int, int]] = None,
    ) -> None: ...
    @staticmethod
    def from_json(json: str) -> ArchSpec:
        """Parse an architecture spec from a JSON string.

        Args:
            json (str): JSON string containing the architecture spec.

        Returns:
            ArchSpec: The parsed architecture spec.

        Raises:
            ValueError: If the JSON is malformed or missing required fields.
        """
        ...

    def to_json(self) -> str:
        """Serialize this architecture spec to a JSON string.

        Returns:
            str: JSON representation of the architecture spec.

        Raises:
            ValueError: If serialization fails.
        """
        ...

    @staticmethod
    def from_json_validated(json: str) -> ArchSpec:
        """Parse an architecture spec from JSON and validate it.

        Equivalent to calling ``from_json()`` followed by ``validate()``.

        Args:
            json (str): JSON string containing the architecture spec.

        Returns:
            ArchSpec: The parsed and validated architecture spec.

        Raises:
            ValueError: If the JSON is malformed or missing required fields.
            ArchSpecError: If structural validation fails.
        """
        ...

    def validate(self) -> None:
        """Validate the architecture specification.

        Checks structural constraints (zone coverage, bus consistency,
        site/word bounds, etc.). Collects all errors and raises once
        with the full list.

        Raises:
            ArchSpecError: With ``.errors`` list containing individual
                error subclass instances.
        """
        ...

    @property
    def version(self) -> tuple[int, int]:
        """Spec version as ``(major, minor)``."""
        ...

    @property
    def words(self) -> list[Word]:
        """Word definitions."""
        ...

    @property
    def zones(self) -> list[Zone]:
        """Zone definitions."""
        ...

    @property
    def zone_buses(self) -> list[ZoneBus]:
        """Inter-zone word buses."""
        ...

    @property
    def modes(self) -> list[Mode]:
        """Operational modes."""
        ...

    @property
    def sites_per_word(self) -> int:
        """Number of sites in each word (0 if no words)."""
        ...

    @property
    def feed_forward(self) -> bool:
        """Whether the device supports mid-circuit measurement with classical feedback."""
        ...

    @property
    def atom_reloading(self) -> bool:
        """Whether the device supports reloading atoms after initial fill."""
        ...

    @property
    def blockade_radius(self) -> Optional[float]:
        """Rydberg blockade radius (µm), or None if not provided."""
        ...

    @property
    def aod_capacity(self) -> Optional[tuple[int, int]]:
        """The largest AOD rectangle one shot may drive, as ``(x, y)`` tone
        counts, or None if unlimited."""
        ...

    @property
    def paths(self) -> Optional[list[TransportPath]]:
        """Transport paths between locations, or None."""
        ...

    def word_by_id(self, id: int) -> Optional[Word]:
        """Look up a word by its index.

        Args:
            id (int): Word index in ``words``.

        Returns:
            Word: The word, or None if not found.
        """
        ...

    def zone_by_id(self, id: int) -> Optional[Zone]:
        """Look up a zone by its index.

        Args:
            id (int): Zone index in ``zones``.

        Returns:
            Zone: The zone, or None if not found.
        """
        ...

    def location_position(self, loc: LocationAddress) -> Optional[tuple[float, float]]:
        """Get the ``(x, y)`` physical position for an atom location.

        Args:
            loc (LocationAddress): The location address to look up.

        Returns:
            tuple[float, float]: The ``(x, y)`` position, or None if the zone,
                word, or site is not found.
        """
        ...

    def lane_endpoints(
        self, lane: LaneAddress
    ) -> Optional[tuple[LocationAddress, LocationAddress]]:
        """Resolve a lane address to its source and destination locations.

        Traces through the appropriate bus (site bus, word bus, or zone bus)
        in the specified direction (forward or backward) to determine which
        two ``LocationAddress`` endpoints the lane connects.

        Args:
            lane (LaneAddress): The lane address to resolve.

        Returns:
            tuple[LocationAddress, LocationAddress]: A ``(src, dst)`` pair, or None if the
                lane references an invalid bus, word, or site.
        """
        ...

    def get_cz_partner(self, loc: LocationAddress) -> Optional[LocationAddress]:
        """Get the CZ partner for a given location.

        Searches the zone's ``entangling_pairs`` for a pair containing the
        location's word_id and returns the partner word in the same zone.

        Args:
            loc (LocationAddress): The location address to look up.

        Returns:
            LocationAddress: The partner location, or None if the word is not
                in any entangling pair within its zone.
        """
        ...

    def location_at(self, zone: int, row: int, col: int) -> Optional[LocationAddress]:
        """Resolve a (zone, row, col) grid coordinate to a LocationAddress.

        ``col`` is the grid x-index and ``row`` the grid y-index within
        ``zone``; returns the location whose word site sits at that grid
        position (a unique word_id/site_id within the zone), or None if no
        atom occupies it.
        """
        ...
    # -- Derived topology queries (#464 phase 2) --

    def word_partner_map(self) -> dict[int, int]:
        """Bidirectional word partner map from entangling pairs.

        Returns:
            dict[int, int]: word_id → partner_word_id for every word
                appearing in any zone's ``entangling_pairs``.
        """
        ...

    def word_zone_map(self) -> dict[int, int]:
        """Map each word_id to a preferred zone_id.

        Not ownership: the word template is spec-wide, so every word exists
        in every zone and a ``LocationAddress`` carries its zone explicitly.
        This is the first zone whose ``entangling_pairs``, ``word_buses`` or
        ``words_with_site_buses`` reference the word, else zone 0.

        Returns:
            dict[int, int]: word_id → zone_id.
        """
        ...

    def home_locations(self) -> list[LocationAddress]:
        """Every home (non-staging) location, sorted by (zone, word, site).

        One entry per site of each word in each zone, except where the word
        is a staging word of that zone's entangling pairs.
        """
        ...

    def is_home_position(self, loc: LocationAddress) -> bool:
        """Whether ``loc`` is a home (non-staging) position.

        True when the location's word is not the upper, staging word of an
        entangling pair in the location's own zone. A zone with no
        entangling pairs has no staging positions. False for an
        out-of-range zone or word.
        """
        ...

    def left_cz_word_ids(self) -> list[int]:
        """Sorted left-CZ word IDs.

        The lower word of each entangling pair, plus any word not
        appearing in any pair.

        Returns:
            list[int]: Sorted word IDs.
        """
        ...

    def lane_for_endpoints(
        self, src: LocationAddress, dst: LocationAddress
    ) -> Optional[LaneAddress]:
        """Reverse-lookup: find the lane connecting ``src`` to ``dst``.

        Searches SiteBus, WordBus, and ZoneBus lanes. Exploits the
        LaneAddr encoding to narrow the search to
        ``O(site_buses + word_buses + zone_buses)`` per direction.

        Args:
            src (LocationAddress): Source location.
            dst (LocationAddress): Destination location.

        Returns:
            LaneAddress: The lane, or None if no lane connects them.
        """
        ...

    def zone_location_index(self, loc: LocationAddress, zone_id: int) -> Optional[int]:
        """O(1) flat index of a location within a zone.

        Returns ``word_id * sites_per_word + site_id`` if the location's
        zone matches ``zone_id`` and the word/site are in range, else None.
        """
        ...

    def check_zone(self, addr: ZoneAddress) -> Optional[str]:
        """Check whether a zone address is valid.

        Args:
            addr (ZoneAddress): The zone address to check.

        Returns:
            str: An error message if invalid, or None if valid.
        """
        ...

    def check_locations(
        self, locations: list[LocationAddress]
    ) -> list[LocationGroupError]:
        """Validate a group of location addresses against this architecture.

        Checks for duplicate addresses and invalid zone/word/site combinations.

        Args:
            locations (list[LocationAddress]): Location addresses to validate.

        Returns:
            list[LocationGroupError]: Error instances (empty if all valid).
        """
        ...

    def check_lanes(self, lanes: list[LaneAddress]) -> list[LaneGroupError]:
        """Validate a group of lane addresses against this architecture.

        Checks for duplicates, invalid addresses, bus consistency, and
        AOD constraints.

        Args:
            lanes (list[LaneAddress]): Lane addresses to validate.

        Returns:
            list[LaneGroupError]: Error instances (empty if all valid).
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...

# ── Move Solver ──

@final
class SearchStrategy:
    """Search strategy for the move solver."""

    ASTAR: SearchStrategy
    DFS: SearchStrategy
    BFS: SearchStrategy
    GREEDY: SearchStrategy
    IDS: SearchStrategy
    CASCADE_IDS: SearchStrategy
    CASCADE_DFS: SearchStrategy
    CASCADE_ENTROPY: SearchStrategy
    ENTROPY: SearchStrategy
    PUSH_ROTATE: SearchStrategy

    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...

@final
class DeadlockPolicy:
    """Deadlock handling policy for the move solver."""

    SKIP: DeadlockPolicy
    MOVE_BLOCKERS: DeadlockPolicy
    ALL_MOVES: DeadlockPolicy

    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...

@final
class SolveOptions:
    """Core search-tuning parameters shared by every solver entry point."""

    def __init__(
        self,
        strategy: SearchStrategy = SearchStrategy.ASTAR,
        weight: float = 1.0,
        restarts: int = 1,
        deadlock_policy: DeadlockPolicy = DeadlockPolicy.SKIP,
        lookahead: bool = False,
        top_c: int | None = None,
        fallback_push_rotate: bool = False,
        backwards_search: bool = False,
        cascade_bound: bool = True,
    ) -> None: ...
    @property
    def strategy(self) -> SearchStrategy: ...
    @property
    def weight(self) -> float: ...
    @property
    def restarts(self) -> int: ...
    @property
    def deadlock_policy(self) -> DeadlockPolicy: ...
    @property
    def lookahead(self) -> bool: ...
    @property
    def top_c(self) -> int | None: ...
    @property
    def fallback_push_rotate(self) -> bool: ...
    @property
    def backwards_search(self) -> bool: ...
    @property
    def cascade_bound(self) -> bool:
        """Whether a cascade's A* refinement is gated by the completion bound:
        a child whose ``g + h`` reaches the inner plan's cost is dropped before
        it takes a node. Point goals only. On by default."""
        ...

    def __repr__(self) -> str: ...

@final
class EntropyOptions:
    """Entropy-strategy-specific parameters.

    Only consumed when the strategy is entropy (or a Cascade variant whose
    inner is entropy). Pass via ``MoveSearch.with_entropy_options``.
    """

    def __init__(
        self,
        max_movesets_per_group: int = 3,
        max_goal_candidates: int = 3,
        w_t: float = 0.05,
        collect_entropy_trace: bool = False,
        seed: int = 0,
        completion_bound: str | None = None,
    ) -> None: ...
    @property
    def completion_bound(self) -> str | None:
        """Admissible completion bound for branch-and-bound pruning.

        ``"weighted_distance"`` or ``None`` (no bound). Affects which subtrees
        the entropy search explores, never candidate generation, and never
        yields a worse plan.
        """

    @property
    def max_movesets_per_group(self) -> int: ...
    @property
    def max_goal_candidates(self) -> int: ...
    @property
    def w_t(self) -> float: ...
    @property
    def collect_entropy_trace(self) -> bool: ...
    @property
    def seed(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class EntanglingOptions:
    """Loose-goal entangling-search parameters consumed by
    ``LooseGoalCzPlacement`` and ``RecedingHorizonCzPlacement``.
    """

    def __init__(
        self,
        congestion_weight: float = 0.0,
        occupancy_penalty: float = 1.0,
        hungarian_horizon: int | None = 4,
    ) -> None: ...
    @property
    def congestion_weight(self) -> float: ...
    @property
    def occupancy_penalty(self) -> float: ...
    @property
    def hungarian_horizon(self) -> int | None: ...
    def __repr__(self) -> str: ...

@final
class MoverSelection:
    """How NoHome's CZ phase chooses, for each pair, which qubit moves.

    ``RULE`` applies a fixed per-pair rule. ``RANKED`` (the default) routes the
    rule's choice and the assignment with the shortest Push and Rotate plan.
    If neither routes, it tries the remaining ranked assignments until one
    succeeds. It also tries a distinct assignment that favours sharing buses
    in the same direction, subject to the routing cap. ``ROUTE_ALL`` routes
    the full sample. Both comparisons keep the successful route with the
    fewest move layers, preferring the earlier choice on ties.
    """

    RULE: MoverSelection
    RANKED: MoverSelection
    ROUTE_ALL: MoverSelection

    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __int__(self) -> int: ...

@final
class NoHomeOptions:
    """Tuning parameters for the no-home return assignment."""

    def __init__(
        self,
        gamma: float = 0.85,
        lambda_lookahead: float = 0.5,
        k_candidates: int = 8,
        top_bus_signatures: int = 6,
        bus_reward_rho: int = 1,
        mover_selection: MoverSelection | None = None,
        max_mover_candidates: int = 64,
    ) -> None: ...
    @property
    def gamma(self) -> float: ...
    @property
    def lambda_lookahead(self) -> float: ...
    @property
    def k_candidates(self) -> int: ...
    @property
    def top_bus_signatures(self) -> int: ...
    @property
    def bus_reward_rho(self) -> int: ...
    @property
    def mover_selection(self) -> MoverSelection: ...
    @property
    def max_mover_candidates(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class RecedingHorizonOptions:
    """Orchestration parameters for ``RecedingHorizonCzPlacement``.

    Controls how many candidate Hungarian assignments are tried per stage,
    how far each rollout searches forward, how many layers of the winning
    branch get committed before re-planning, and other tuning knobs.
    """

    def __init__(
        self,
        k_candidates: int = 5,
        rollout_horizon: int = 5,
        commit_depth: int = 3,
        tier0_next_h_weight: float = 0.5,
        weight_grid: list[tuple[float, float]] | None = None,
        fallback_x_decrement: int = 1,
        branch_parallel: bool = True,
        max_expansions_per_rollout: int = 300,
        greedy_first: bool = True,
        inner_beam_width: int = 2,
    ) -> None: ...
    @property
    def k_candidates(self) -> int: ...
    @property
    def rollout_horizon(self) -> int: ...
    @property
    def commit_depth(self) -> int: ...
    @property
    def tier0_next_h_weight(self) -> float: ...
    @property
    def weight_grid(self) -> list[tuple[float, float]]: ...
    @property
    def fallback_x_decrement(self) -> int: ...
    @property
    def branch_parallel(self) -> bool: ...
    @property
    def max_expansions_per_rollout(self) -> int: ...
    @property
    def greedy_first(self) -> bool: ...
    @property
    def inner_beam_width(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class SolveStatus:
    """How a solve ended.

    Compare with members (``result.status == SolveStatus.SOLVED``); comparing
    with a string raises ``TypeError``, since the string labels were retired.
    ``UNSOLVABLE`` is a proof only when the result's ``proof`` is
    ``Proof.NO_PLAN``.
    """

    SOLVED: SolveStatus
    UNSOLVABLE: SolveStatus
    BUDGET_EXCEEDED: SolveStatus

    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Termination:
    """How the search behind a result ended, as the driver's own account.

    ``BUDGET`` ran out of expansions; ``STOPPED`` ended on a rule of its own,
    such as collecting its goal quota; ``EXHAUSTED`` drained its space. Whether
    that is a proof is the result's ``proof``. Comparing with a string raises
    ``TypeError``.
    """

    BUDGET: Termination
    EXHAUSTED: Termination
    STOPPED: Termination

    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Proof:
    """What a result proves: ``OPTIMAL`` (no legal plan is cheaper) or
    ``NO_PLAN`` (no plan exists). Comparing with a string raises ``TypeError``.
    """

    OPTIMAL: Proof
    NO_PLAN: Proof

    @property
    def name(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class BoundStats:
    """Branch-and-bound pruning statistics from one solve."""

    @property
    def cuts_by_g(self) -> int:
        """Cuts the accumulated cost alone could make."""
        ...

    @property
    def cuts_by_h(self) -> int:
        """Cuts only the bound could make."""
        ...

    @property
    def cuts_infeasible(self) -> int:
        """Branches cut because the bound proved them infeasible."""
        ...

    @property
    def cut_depth_sum(self) -> int:
        """Sum of the depths at which the bound cut."""
        ...

    @property
    def cut_depth_g_only_sum(self) -> int:
        """Sum of the depths at which the cost alone would have cut."""
        ...

    @property
    def root_lower_bound(self) -> float:
        """A certified lower bound on the instance optimum."""
        ...

    @property
    def incumbent_cost(self) -> float | None:
        """Cost of the best plan found, or None if none was."""
        ...

    @property
    def optimality_gap(self) -> float | None:
        """``(incumbent - root_lower_bound) / incumbent``, or None when unsolved."""
        ...

@final
class SolveResult:
    """Result of a move synthesis solve.

    Returned by ``TargetSolver.solve()``, and as ``PlacementResult.result`` by
    the placements' ``place()``. Check ``status`` to determine whether a
    solution was found.
    """

    @property
    def status(self) -> SolveStatus:
        """How the solve ended; see ``SolveStatus``."""
        ...

    @property
    def move_layers(self) -> list[list[LaneAddress]]:
        """Move layers as lists of LaneAddress objects.

        Empty when ``status`` is not ``SolveStatus.SOLVED``.
        """
        ...

    @property
    def goal_config(self) -> dict[int, LocationAddress]:
        """Goal configuration as qubit_id -> LocationAddress mapping.

        Equals the initial configuration when ``status`` is not
        ``SolveStatus.SOLVED``.
        """
        ...

    @property
    def nodes_expanded(self) -> int:
        """Number of nodes expanded during search."""
        ...

    @property
    def cost(self) -> float:
        """Total path cost. 0.0 when ``status`` is not ``SolveStatus.SOLVED``."""
        ...

    @property
    def bound_stats(self) -> Optional[BoundStats]:
        """Branch-and-bound pruning statistics, or ``None`` when no bound ran:
        an unbounded solve measured nothing. A bound runs when
        ``EntropyOptions.completion_bound`` is set, or when a cascade
        strategy's refinement is gated (``SolveOptions.cascade_bound``), which
        needs no ``completion_bound``."""
        ...

    @property
    def proof(self) -> Optional[Proof]:
        """What the result proves, or ``None``.

        ``Proof.OPTIMAL``: the plan is optimal. On the entropy driver that is
        the root certificate: the plan's cost reached ``h(root)``, a lower
        bound on every legal plan, so none is cheaper -- including plans the
        generator would never have proposed. ``Proof.NO_PLAN``: no plan exists.

        ``None`` is not "suboptimal" or "solvable", it is "unproven": most
        solves end on their expansion budget.
        """
        ...

    @property
    def termination(self) -> Termination:
        """How the search ended; see ``Termination``."""
        ...

    @property
    def deadlocks(self) -> int:
        """Number of nodes at which the generator had nothing useful to offer.

        Counts both "nothing scored an improvement" and "nothing was executable"
        (every rectangle rejected). **Not** a count of escape moves taken: the
        counter is incremented before ``deadlock_policy`` is consulted, so under
        the default ``SKIP`` it records nodes where nothing was generated in
        response. Read it as "how often the search got stuck".
        """
        ...

    @property
    def entropy_trace(self) -> Optional[EntropyTrace]:
        """Optional entropy-search trace when ``collect_entropy_trace=True`` was set."""
        ...

    def __repr__(self) -> str: ...

@final
class EntropyTrace:
    """Entropy-search trace returned by ``SolveResult.entropy_trace``."""

    @property
    def root_node_id(self) -> int: ...
    @property
    def best_buffer_size(self) -> int: ...
    @property
    def steps(self) -> list[EntropyTraceStep]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class EntropyTraceStep:
    """One step in an entropy-search trace."""

    @property
    def event(self) -> str: ...
    @property
    def node_id(self) -> int: ...
    @property
    def parent_node_id(self) -> Optional[int]: ...
    @property
    def depth(self) -> int: ...
    @property
    def entropy(self) -> int: ...
    @property
    def unresolved_count(self) -> int: ...
    @property
    def moveset(self) -> Optional[list[tuple[int, int, int, int, int, int]]]: ...
    @property
    def candidate_movesets(
        self,
    ) -> list[list[tuple[int, int, int, int, int, int]]]: ...
    @property
    def candidate_index(self) -> Optional[int]: ...
    @property
    def reason(self) -> Optional[str]: ...
    @property
    def state_seen_node_id(self) -> Optional[int]: ...
    @property
    def no_valid_moves_qubit(self) -> Optional[int]: ...
    @property
    def trigger_node_id(self) -> Optional[int]: ...
    @property
    def configuration(self) -> list[tuple[int, int, int, int]]: ...
    @property
    def parent_configuration(self) -> Optional[list[tuple[int, int, int, int]]]: ...
    @property
    def moveset_score(self) -> Optional[float]: ...
    @property
    def best_buffer_node_ids(self) -> list[int]: ...
    def __repr__(self) -> str: ...

@final
class MovesetMetrics:
    """Per-moveset scoring breakdown returned by ``EntropyScorer.metrics``."""

    @property
    def distance_progress(self) -> float: ...
    @property
    def arrived(self) -> int: ...
    @property
    def mobility_before(self) -> float: ...
    @property
    def mobility_after(self) -> float: ...
    @property
    def mobility_gain(self) -> float: ...
    @property
    def closer(self) -> list[int]:
        """Qubit ids whose blended distance to target strictly improved."""
        ...

    @property
    def further(self) -> list[int]:
        """Qubit ids whose blended distance to target strictly degraded."""
        ...

    @property
    def score(self) -> float:
        """``alpha * distance_progress + beta * arrived + gamma * mobility_gain``."""
        ...

    def __repr__(self) -> str: ...

@final
class EntropyScorer:
    """Rust-backed moveset scorer for the entropy-guided search formula."""

    def __init__(
        self,
        arch_spec: ArchSpec,
        target: dict[int, LocationAddress],
        blocked: Optional[list[LocationAddress]] = None,
        alpha: float = 80.0,
        beta: float = 3.0,
        gamma: float = 3.1,
        w_t: float = 0.05,
    ) -> None: ...
    def metrics(
        self,
        current_config: dict[int, LocationAddress],
        moveset: list[LaneAddress],
    ) -> MovesetMetrics:
        """Compute the metrics breakdown after applying ``moveset`` to ``current_config``.

        ``moveset`` entries are ``LaneAddress`` objects matching the format
        returned by ``SolveResult.move_layers``.
        """
        ...

    def score_moveset(
        self,
        current_config: dict[int, LocationAddress],
        moveset: list[LaneAddress],
    ) -> float:
        """Shorthand for ``scorer.metrics(current, moveset).score``."""
        ...

    @property
    def alpha(self) -> float: ...
    @property
    def beta(self) -> float: ...
    @property
    def gamma(self) -> float: ...
    @property
    def w_t(self) -> float: ...

@final
class DefaultTargetGenerator:
    """Default target generator: moves control qubits to CZ blockade partners."""

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

@final
class CandidateAttempt:
    """One candidate a placement tried, in order."""

    @property
    def candidate_index(self) -> int:
        """Index of the candidate in the order the placement generated them."""
        ...

    @property
    def status(self) -> SolveStatus:
        """How routing the candidate ended."""
        ...

    @property
    def nodes_expanded(self) -> int:
        """Nodes expanded routing it."""
        ...

    @property
    def score(self) -> float | None:
        """The score a candidate evaluator gave it, or None if nothing ranked
        the candidates."""
        ...

@final
class PlacementResult:
    """The outcome of placing one CZ stage (``*CzPlacement.place``)."""

    @property
    def result(self) -> SolveResult:
        """The routing result. On success its ``goal_config`` is the chosen
        placement. On failure it is usually the stage's starting
        configuration, but a placement that commits layers before failing
        (``RecedingHorizonCzPlacement``) returns those layers and the
        configuration they reach instead: read ``move_layers`` and
        ``goal_config`` together."""
        ...

    @property
    def chosen(self) -> int | None:
        """Which candidate won, for placements that enumerate candidates; None
        when none won or the placement does not enumerate them."""
        ...

    @property
    def attempts(self) -> list[CandidateAttempt]:
        """Every candidate tried, in order. Empty for placements that do not
        enumerate candidates."""
        ...

    @property
    def total_expansions(self) -> int:
        """Expansions across every leg and candidate of the placement."""
        ...

    @property
    def candidates_tried(self) -> int:
        """Candidates actually routed (validation failures are not counted)."""
        ...

@final
class SearchEngine:
    """Precomputed search engine bound to an architecture.

    Holds the lane index and any cached data reused across solves.
    Construct once per architecture; share across multiple solvers.
    """

    @staticmethod
    def from_arch_spec(arch: ArchSpec) -> SearchEngine:
        """Create a ``SearchEngine`` from a native ``ArchSpec`` object.

        Raises ``ArchSpecError`` (with every individual problem in its
        ``errors`` list) for a spec that fails structural validation: the
        search assumes per-bus acyclicity rather than checking it, so a cyclic
        bus would otherwise be routed as if a rotation were a legal AOD
        operation.
        """
        ...

    @staticmethod
    def from_json(arch_spec_json: str) -> SearchEngine:
        """Create a ``SearchEngine`` from an ArchSpec JSON string, **without
        validating the spec**.

        Prefer :meth:`from_json_validated`. The search layers assume per-bus
        acyclicity and endpoint uniqueness rather than checking them, so an
        unvalidated spec with a cyclic bus would be routed as if a rotation
        were a legal AOD operation.
        """
        ...

    @staticmethod
    def from_json_validated(arch_spec_json: str) -> SearchEngine:
        """Create a ``SearchEngine`` from an ArchSpec JSON string, rejecting a
        spec that fails structural validation.

        Raises ``ArchSpecError`` (with every individual problem in its
        ``errors`` list) for an invalid spec, or ``ValueError`` for malformed
        JSON.
        """
        ...

    def __repr__(self) -> str: ...

@final
class MoveSearch:
    """Search algorithm configuration bundle.

    Combine a strategy (entropy, A*, IDS, …) with its tuning options.
    Build via the factory class methods, then pass to ``TargetSolver`` or
    the ``CzPlacement`` constructors.
    """

    @staticmethod
    def entropy(
        options: Optional[SolveOptions] = None,
        entropy_options: Optional[EntropyOptions] = None,
    ) -> MoveSearch:
        """Entropy-guided search. Strategy is always forced to entropy."""
        ...

    @staticmethod
    def astar(
        weight: float = 1.0,
        options: Optional[SolveOptions] = None,
    ) -> MoveSearch:
        """Weighted A* search. ``weight`` always overrides ``options.weight``."""
        ...

    @staticmethod
    def ids(options: Optional[SolveOptions] = None) -> MoveSearch:
        """Iterative-deepening search. Strategy is always forced to IDS."""
        ...

    @staticmethod
    def cascade_ids(options: Optional[SolveOptions] = None) -> MoveSearch:
        """Cascade: IDS followed by entropy refinement."""
        ...

    @staticmethod
    def cascade_dfs(options: Optional[SolveOptions] = None) -> MoveSearch:
        """Cascade: DFS followed by entropy refinement."""
        ...

    @staticmethod
    def cascade_entropy(
        options: Optional[SolveOptions] = None,
        entropy_options: Optional[EntropyOptions] = None,
    ) -> MoveSearch:
        """Cascade: entropy followed by a second entropy pass."""
        ...

    def with_options(self, options: SolveOptions) -> MoveSearch:
        """Return a copy with replaced ``SolveOptions``."""
        ...

    def with_entropy_options(self, entropy_options: EntropyOptions) -> MoveSearch:
        """Return a copy with replaced ``EntropyOptions``."""
        ...

    @property
    def strategy(self) -> SearchStrategy:
        """The search strategy enum value."""
        ...

    @property
    def backwards_search(self) -> bool:
        """Whether the carried ``SolveOptions`` requests mirrored solving."""
        ...

    def __repr__(self) -> str: ...

@final
class TargetSolver:
    """Single-target fixed-placement solver.

    Takes a ``SearchEngine`` and a ``MoveSearch``. Call ``solve()`` to
    route atoms from an initial to a target configuration.
    """

    def __init__(self, engine: SearchEngine, search: MoveSearch) -> None: ...
    def solve(
        self,
        initial: dict[int, LocationAddress],
        target: dict[int, LocationAddress],
        blocked: list[LocationAddress],
        max_expansions: int | None = None,
    ) -> SolveResult:
        """Solve a fixed-target routing problem."""
        ...

    def __repr__(self) -> str: ...

@final
class SingleHeuristicCzPlacement:
    """CZ placement via a target generator + single-heuristic routing.

    Generates candidate target configurations with ``DefaultTargetGenerator``,
    validates each, then routes from ``initial`` to the first valid candidate
    within the shared expansion budget.
    """

    def __init__(self, solver: TargetSolver) -> None: ...
    def place(
        self,
        initial: dict[int, LocationAddress],
        pairs: list[tuple[int, int]],
        blocked: list[LocationAddress],
        max_expansions: int | None = None,
        future_layers: list[list[tuple[int, int]]] | None = None,
        candidates: list[dict[int, LocationAddress]] | None = None,
    ) -> PlacementResult:
        """Place and route one CZ stage.

        ``pairs`` are the stage's ``(control, target)`` CZ pairs;
        ``future_layers`` are later stages, nearest first, for placements that
        look ahead. ``candidates``, when given, are the target placements to
        try, in order, instead of ``DefaultTargetGenerator``'s. Each is
        validated before it is routed and skipped if it fails: it must place
        exactly ``initial``'s qubits, at valid and distinct locations, with
        every pair on CZ partner sites (in either direction).
        """
        ...

    def __repr__(self) -> str: ...

@final
class LooseGoalCzPlacement:
    """CZ placement via loose-goal routing.

    Simultaneously discovers the entangling placement and the routing path.
    """

    def __init__(
        self,
        engine: SearchEngine,
        search: MoveSearch,
        entangling_options: EntanglingOptions | None = None,
    ) -> None: ...
    def place(
        self,
        initial: dict[int, LocationAddress],
        pairs: list[tuple[int, int]],
        blocked: list[LocationAddress],
        max_expansions: int | None = None,
        future_layers: list[list[tuple[int, int]]] | None = None,
    ) -> PlacementResult:
        """Place and route one CZ stage.

        ``pairs`` are the stage's ``(control, target)`` CZ pairs;
        ``future_layers`` are later stages, nearest first, for placements that
        look ahead.
        """
        ...

    def __repr__(self) -> str: ...

@final
class RecedingHorizonCzPlacement:
    """CZ placement via receding-horizon (MPC-style) loose-goal routing."""

    def __init__(
        self,
        engine: SearchEngine,
        search: MoveSearch,
        entangling_options: EntanglingOptions | None = None,
        rh_options: RecedingHorizonOptions | None = None,
    ) -> None: ...
    def place(
        self,
        initial: dict[int, LocationAddress],
        pairs: list[tuple[int, int]],
        blocked: list[LocationAddress],
        max_expansions: int | None = None,
        future_layers: list[list[tuple[int, int]]] | None = None,
    ) -> PlacementResult:
        """Place and route one CZ stage.

        ``pairs`` are the stage's ``(control, target)`` CZ pairs;
        ``future_layers`` are later stages, nearest first, for placements that
        look ahead.
        """
        ...

    def __repr__(self) -> str: ...

@final
class NoHomeCzPlacement:
    """Two-phase no-home CZ placement."""

    def __init__(
        self,
        engine: SearchEngine,
        search: MoveSearch,
        nohome_options: NoHomeOptions | None = None,
    ) -> None: ...
    def place(
        self,
        initial: dict[int, LocationAddress],
        pairs: list[tuple[int, int]],
        blocked: list[LocationAddress],
        max_expansions: int | None = None,
        future_layers: list[list[tuple[int, int]]] | None = None,
    ) -> PlacementResult:
        """Place and route one CZ stage.

        ``pairs`` are the stage's ``(control, target)`` CZ pairs;
        ``future_layers`` are later stages, nearest first, for placements that
        look ahead.
        """
        ...

    def __repr__(self) -> str: ...

# ── AtomStateData ──

@final
class ValidatedMoves:
    """A lane group proven executable against the ``AtomStateData`` it was
    validated with.

    Obtainable only from ``AtomStateData.validate_moves``; feed it to
    ``AtomStateData.apply_validated`` on the same state it was validated
    against.
    """

    @property
    def movers(
        self,
    ) -> list[tuple[int, LocationAddress, LocationAddress, LaneAddress]]:
        """The resolved mover assignments as ``(qubit, src, dst, lane)`` tuples."""
        ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

class AtomStateData:
    """Tracks qubit-to-location mappings as atoms move through the architecture.

    Immutable value type backed by a Rust implementation. Used by the IR
    analysis pipeline to simulate atom movement, detect collisions, and
    identify CZ gate pairings.

    All mutation methods (``add_atoms``, ``apply_moves``) return new instances.
    The two primary maps are kept as a bidirectional index: given a location
    you can find the qubit, and given a qubit you can find the location. When
    a move causes two atoms to occupy the same site, both are removed from the
    location maps and recorded in ``collision``.

    All integer arguments are validated to fit in u32 range (0 to 2^32 - 1).

    Args:
        locations_to_qubit (Optional[dict[LocationAddress, int]]): Reverse index
            from location to qubit id, default = None (empty).
        qubit_to_locations (Optional[dict[int, LocationAddress]]): Forward index
            from qubit id to location, default = None (empty).
        collision (Optional[dict[int, int]]): Cumulative collision record -- key is
            the moving qubit, value is the qubit it displaced, default = None (empty).
        prev_lanes (Optional[dict[int, LaneAddress]]): Lane each qubit used in
            the most recent move step, default = None (empty).
        move_count (Optional[dict[int, int]]): Cumulative move count per qubit,
            default = None (empty).
    """

    def __init__(
        self,
        locations_to_qubit: Optional[dict[LocationAddress, int]] = None,
        qubit_to_locations: Optional[dict[int, LocationAddress]] = None,
        collision: Optional[dict[int, int]] = None,
        prev_lanes: Optional[dict[int, LaneAddress]] = None,
        move_count: Optional[dict[int, int]] = None,
    ) -> None: ...
    @staticmethod
    def from_qubit_locations(locations: dict[int, LocationAddress]) -> AtomStateData:
        """Create a state from a mapping of qubit ids to locations.

        Builds both forward and reverse location maps. Collision, prev_lanes,
        and move_count are initialized to empty.

        Args:
            locations (dict[int, LocationAddress]): Mapping from qubit id to
                its initial location.

        Returns:
            AtomStateData: A new state with the given qubit placements.

        Raises:
            ValueError: If any qubit id is negative or exceeds u32 max.
        """
        ...

    @staticmethod
    def from_location_list(locations: list[LocationAddress]) -> AtomStateData:
        """Create a state from an ordered list of locations.

        Qubit ids are assigned sequentially starting from 0 based on list
        position (i.e. ``locations[0]`` gets qubit 0, ``locations[1]`` gets
        qubit 1, etc.).

        Args:
            locations (list[LocationAddress]): Ordered list of initial qubit
                locations.

        Returns:
            AtomStateData: A new state with sequential qubit ids.
        """
        ...

    @property
    def locations_to_qubit(self) -> dict[LocationAddress, int]:
        """Reverse index: location to qubit id occupying that site."""
        ...

    @property
    def qubit_to_locations(self) -> dict[int, LocationAddress]:
        """Forward index: qubit id to current physical location."""
        ...

    @property
    def collision(self) -> dict[int, int]:
        """Cumulative record of qubit collisions from ``apply_moves`` calls.

        Entries persist across successive ``apply_moves`` calls and are only
        cleared by constructors or ``add_atoms``. Key is the moving qubit id,
        value is the qubit id it displaced. Both qubits are removed from the
        location maps when a collision occurs.
        """
        ...

    @property
    def prev_lanes(self) -> dict[int, LaneAddress]:
        """Lane used by each qubit in the most recent ``apply_moves`` call.

        Only contains entries for qubits that actually moved in the last step.
        """
        ...

    @property
    def move_count(self) -> dict[int, int]:
        """Cumulative move count for each qubit across all ``apply_moves`` calls."""
        ...

    def add_atoms(self, locations: dict[int, LocationAddress]) -> AtomStateData:
        """Add atoms at new locations, returning a new state.

        The new state inherits the current location maps plus the new atoms.
        Collision, prev_lanes, and move_count are reset to empty.

        Args:
            locations (dict[int, LocationAddress]): Mapping from qubit id to
                location for the new atoms.

        Returns:
            AtomStateData: A new state with the additional atoms placed.

        Raises:
            ValueError: If any qubit id is negative or exceeds u32 max.
            RuntimeError: If a qubit id already exists in this state or a
                location is already occupied.
        """
        ...

    def apply_moves(
        self, lanes: list[LaneAddress], arch_spec: ArchSpec
    ) -> Optional[AtomStateData]:
        """Apply a group of lane moves simultaneously and return the new state.

        All lanes execute as one AOD transport operation: endpoints are
        resolved against the pre-move state, so for any valid lane group
        the result is independent of lane order, and a destination counts
        as free when its occupant moves in the same group (conveyor chains
        are legal). A qubit that lands on an atom which does not move in
        this group collides: both are recorded in ``collision`` and removed
        from the location maps. Lanes whose source location has no qubit
        are silently skipped.

        Args:
            lanes (list[LaneAddress]): Sequence of lane addresses to apply.
            arch_spec (ArchSpec): Architecture specification for resolving
                lane endpoints.

        Returns:
            Optional[AtomStateData]: A new state reflecting the moves, or
                ``None`` if any lane address is invalid.
        """
        ...

    def validate_moves(
        self, lanes: list[LaneAddress], arch_spec: ArchSpec
    ) -> ValidatedMoves:
        """Validate that a lane group can execute against this state.

        Runs the static lane-group checks plus the occupancy rules, all
        resolved against the pre-move state: every occupied destination
        must be vacated by a lane in the same group (uniformly for mover
        and empty-source filler lanes), and no two lanes may share a
        destination.

        Args:
            lanes (list[LaneAddress]): The lane group to validate.
            arch_spec (ArchSpec): Architecture specification for resolving
                lane endpoints (assumed structurally valid).

        Returns:
            ValidatedMoves: A token for ``apply_validated``.

        Raises:
            MoveValidationError: If the group cannot execute; its
                ``errors`` attribute carries every individual error.
        """
        ...

    def apply_validated(self, moves: ValidatedMoves) -> AtomStateData:
        """Apply a validated lane group and return the resulting state.

        Total on a token produced by ``validate_moves`` on this same state:
        validation has already ruled out every collision, so no atom is
        destroyed or silently skipped.

        Args:
            moves (ValidatedMoves): Token from ``validate_moves``.

        Returns:
            AtomStateData: A new state reflecting the moves.

        Raises:
            MoveValidationError: If the token is stale — produced against a
                different state, or against this one before it moved on.
                Carries ``StaleValidatedMovesError`` /
                ``DestinationOccupiedError`` instances in ``errors``.
        """
        ...

    def get_qubit(self, location: LocationAddress) -> Optional[int]:
        """Look up which qubit (if any) occupies the given location.

        Args:
            location (LocationAddress): The physical location to query.

        Returns:
            Optional[int]: The qubit id at that location, or ``None`` if empty.
        """
        ...

    def get_qubit_pairing(
        self, zone_address: ZoneAddress, arch_spec: ArchSpec
    ) -> Optional[tuple[list[int], list[int], list[int]]]:
        """Find CZ gate control/target qubit pairings within a zone.

        For each qubit in the zone, checks whether the CZ pair site (via
        the arch spec's entangling zone pairs) is also occupied. If both
        sites have qubits, they form a control/target pair.

        Args:
            zone_address (ZoneAddress): The zone to search for pairings.
            arch_spec (ArchSpec): Architecture specification with CZ pair data.

        Returns:
            Optional[tuple[list[int], list[int], list[int]]]: A tuple
                ``(controls, targets, unpaired)`` where ``controls[i]`` and
                ``targets[i]`` are paired for a CZ gate, and ``unpaired``
                contains qubits whose pair site is empty or doesn't exist.
                Results are sorted by qubit id. Returns ``None`` if the zone
                address is invalid.
        """
        ...

    def copy(self) -> AtomStateData:
        """Return a shallow copy of this state.

        Returns:
            AtomStateData: A copy with identical field values.
        """
        ...

    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...

# ── Instruction ──

ValueType = Literal[
    "undef", "str", "bool", "i64", "u32", "u64", "f64", "fn_ref", "heap_ref"
]
"""vihaco's value types, spelled as the ``sst`` text format spells them."""

@final
class Instruction:
    """A single bytecode instruction.

    Instructions are created via static factory methods -- there is no
    direct constructor. All instances are immutable.

    Instruction categories:

    - **Constants**: Push typed values onto the stack.
    - **Stack and locals**: Duplicate the top (dup), and park values in a
      function's locals and bring them back (store, load).
    - **Atom ops**: Fill sites and move atoms (initial_fill, fill, move).
    - **Gates**: Quantum gate operations (local_r, local_rz, global_r, global_rz, cz).
    - **Measurement**: Measure atoms and await results.
    - **Arrays**: Construct and index arrays (new_array, get_item).
    - **Data**: Build detector and observable records.
    - **Control flow**: Return and halt.
    """

    # -- Constants --

    @staticmethod
    def const_float(value: float) -> Instruction:
        """Push a 64-bit float constant onto the stack.

        Args:
            value (float): The float value to push.

        Returns:
            Instruction: The constant instruction.
        """
        ...

    @staticmethod
    def const_int(value: int) -> Instruction:
        """Push a 64-bit signed integer constant onto the stack.

        Args:
            value (int): The signed integer value to push.

        Returns:
            Instruction: The constant instruction.
        """
        ...

    @staticmethod
    def const_loc(zone_id: int, word_id: int, site_id: int) -> Instruction:
        """Push a location address constant onto the stack.

        Args:
            zone_id (int): Zone identifier (0..255).
            word_id (int): Word identifier (0..65535).
            site_id (int): Site identifier (0..65535).

        Returns:
            Instruction: The constant instruction.
        """
        ...

    @staticmethod
    def const_lane(
        move_type: MoveType,
        zone_id: int,
        word_id: int,
        site_id: int,
        bus_id: int,
        direction: Direction = ...,
    ) -> Instruction:
        """Push a lane address constant onto the stack.

        Args:
            move_type (MoveType): SITE, WORD, or ZONE.
            zone_id (int): Zone identifier (0..255).
            word_id (int): Word identifier (0..65535).
            site_id (int): Site identifier (0..65535).
            bus_id (int): Bus identifier (0..65535).
            direction (Direction): FORWARD or BACKWARD. Default: FORWARD.

        Returns:
            Instruction: The constant instruction.
        """
        ...

    @staticmethod
    def const_zone(zone_id: int) -> Instruction:
        """Push a zone address constant onto the stack.

        Args:
            zone_id (int): Zone identifier (0..255).

        Returns:
            Instruction: The constant instruction.
        """
        ...
    # -- Stack manipulation --

    @staticmethod
    def dup() -> Instruction:
        """Duplicate the top stack value.

        Returns:
            Instruction: The dup instruction.
        """
        ...
    # -- Locals --
    #
    # There is no ``pop`` or ``swap``. A function's locals are slots of their
    # own below its operands, so ``store`` parks a value out of their way and
    # ``load`` brings a copy back: ``store(t, 0)`` discards the top, and
    # ``store(t, 0), store(t, 1), load(t, 0), load(t, 1)`` swaps the top two.

    @staticmethod
    def load(value_type: str, index: int) -> Instruction:
        """Push a copy of local ``index``.

        The local must hold a ``value_type``, or the ``Undefined``
        placeholder — unwritten, or a lanes op's result stored there — which
        reads as that type's zero. ``"undef"`` reads the placeholder back as
        itself, and refuses a concrete value.

        Args:
            value_type: The type the local holds, spelled as in the text
                format — one of the ``ValueType`` names.
            index: Local slot, ``u32``.

        Returns:
            Instruction: The load instruction.

        Raises:
            ValueError: If ``value_type`` is not one of vihaco's types, or
                ``index`` is negative or does not fit in a ``u32``.
        """
        ...

    @staticmethod
    def store(value_type: str, index: int) -> Instruction:
        """Pop the top of the stack into local ``index``.

        Args:
            value_type: The type of the value stored, spelled as in the text
                format — one of the ``ValueType`` names. A placeholder a lanes
                op pushed may be stored as any type.
            index: Local slot, ``u32``.

        Returns:
            Instruction: The store instruction.

        Raises:
            ValueError: If ``value_type`` is not one of vihaco's types, or
                ``index`` is negative or does not fit in a ``u32``.
        """
        ...
    # -- Atom operations --

    @staticmethod
    def initial_fill(arity: int) -> Instruction:
        """Initial atom fill. Must be the first non-constant instruction.

        Pops ``arity`` location addresses from the stack.

        Args:
            arity (int): Number of location addresses to pop.

        Returns:
            Instruction: The initial_fill instruction.
        """
        ...

    @staticmethod
    def fill(arity: int) -> Instruction:
        """Fill atom sites.

        Pops ``arity`` location addresses from the stack.

        Args:
            arity (int): Number of location addresses to pop.

        Returns:
            Instruction: The fill instruction.
        """
        ...

    @staticmethod
    def move_(arity: int) -> Instruction:
        """Move atoms along lanes.

        Pops ``arity`` lane addresses from the stack.

        Args:
            arity (int): Number of lane addresses to pop.

        Returns:
            Instruction: The move instruction.

        Note: Named ``move_`` to avoid shadowing the Python builtin.
        """
        ...
    # -- Gate operations --

    @staticmethod
    def local_r(arity: int) -> Instruction:
        """Local R rotation gate on ``arity`` locations.

        Pops phi (axis angle) and theta (rotation angle), then ``arity`` locations from the stack.

        Args:
            arity (int): Number of locations to apply the gate to.

        Returns:
            Instruction: The local_r instruction.
        """
        ...

    @staticmethod
    def local_rz(arity: int) -> Instruction:
        """Local Rz rotation gate on ``arity`` locations.

        Pops theta (rotation angle), then ``arity`` locations from the stack.

        Args:
            arity (int): Number of locations to apply the gate to.

        Returns:
            Instruction: The local_rz instruction.
        """
        ...

    @staticmethod
    def global_r() -> Instruction:
        """Global R rotation gate.

        Pops phi (axis angle) and theta (rotation angle) from the stack.

        Returns:
            Instruction: The global_r instruction.
        """
        ...

    @staticmethod
    def global_rz() -> Instruction:
        """Global Rz rotation gate.

        Pops theta (rotation angle) from the stack.

        Returns:
            Instruction: The global_rz instruction.
        """
        ...

    @staticmethod
    def cz() -> Instruction:
        """CZ entangling gate.

        Pops a zone address from the stack.

        Returns:
            Instruction: The cz instruction.
        """
        ...
    # -- Measurement --

    @staticmethod
    def measure(arity: int) -> Instruction:
        """Measure atoms in ``arity`` zones.

        Pops ``arity`` zone addresses from the stack; pushes ``arity``
        measure futures (one per zone).

        Args:
            arity (int): Number of zones to measure.

        Returns:
            Instruction: The measure instruction.
        """
        ...

    @staticmethod
    def await_measure() -> Instruction:
        """Block until the most recent measurement completes.

        Pops one measurement future from the stack (linear consumption)
        and pushes one array reference holding the resolved measurement
        results.

        Returns:
            Instruction: The await_measure instruction.
        """
        ...
    # -- Array operations --

    @staticmethod
    def new_array(type_tag: int, dim0: int, dim1: int = 0) -> Instruction:
        """Create a new array.

        Pops ``dim0 * max(dim1, 1)`` values of any type from the stack
        (the array's initial elements) and pushes a new array reference.

        Args:
            type_tag (int): Element type tag.
            dim0 (int): First dimension size (must be > 0).
            dim1 (int): Second dimension size, default = 0 (1-D array).

        Returns:
            Instruction: The new_array instruction.
        """
        ...

    @staticmethod
    def get_item(ndims: int) -> Instruction:
        """Index into an array.

        Pops ``ndims`` index values then the array from the stack.

        Args:
            ndims (int): Number of index dimensions to pop.

        Returns:
            Instruction: The get_item instruction.
        """
        ...
    # -- Data construction --

    @staticmethod
    def set_detector() -> Instruction:
        """Build a detector record from the top-of-stack array.

        Pops one array reference from the stack and pushes one
        detector reference.

        Returns:
            Instruction: The set_detector instruction.
        """
        ...

    @staticmethod
    def set_observable() -> Instruction:
        """Build an observable record from the top-of-stack array.

        Pops one array reference from the stack and pushes one
        observable reference.

        Returns:
            Instruction: The set_observable instruction.
        """
        ...
    # -- Control flow --

    @staticmethod
    def return_() -> Instruction:
        """Return from the current program.

        Pops one value of any type from the stack as the return value.

        Returns:
            Instruction: The return instruction.

        Note: Named ``return_`` to avoid shadowing the Python keyword.
        """
        ...

    @staticmethod
    def halt() -> Instruction:
        """Halt execution.

        Returns:
            Instruction: The halt instruction.
        """
        ...
    # -- Instance members --

    @property
    def opcode(self) -> int:
        """Packed 16-bit opcode: ``(device_code << 8) | instruction_code``.

        Device codes are ``0x00`` for the CPU and ``0x01`` for the lanes
        device. Both halves are assigned by declaration order, so they shift
        whenever either instruction set gains a variant — compare identity with
        :meth:`op_name`, not with a literal opcode.
        """
        ...

    def device(self) -> str:
        """The device this instruction belongs to: ``"cpu"`` or ``"lanes"``.

        The stack and arithmetic ops come from vihaco-cpu's CPU component; the
        atom-movement, gate, measurement and array ops are the lanes device's.
        In ``.sst`` text this is the prefix before ``::``.
        """
        ...

    def op_name(self) -> str:
        """Lowercase snake_case opcode name, without the device prefix or
        dialect head — ``"move"`` for ``lanes::lanes.move``.

        Factory methods use trailing underscores for Python-keyword conflicts
        (``Instruction.move_()``, ``Instruction.return_()``), but ``op_name``
        returns the bare names: ``"move"`` and ``"return"``.

        Two names deliberately differ from the text mnemonic because the
        decoder depends on them: the constants are ``"const_float"`` /
        ``"const_int"`` rather than vihaco-cpu's single typed ``const``, and
        ``"return"`` keeps its spelling rather than vihaco-cpu's ``ret``.
        """
        ...

    def arity(self) -> int:
        """Arity field for opcodes that carry one.

        Valid on ``initial_fill``, ``fill``, ``move``, ``local_r``,
        ``local_rz``, ``measure``.

        Raises:
            RuntimeError: If called on an opcode without an arity field.
        """
        ...

    def float_value(self) -> float:
        """Value attribute of a ``const_float`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def int_value(self) -> int:
        """Value attribute of a ``const_int`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def location_address(self) -> LocationAddress:
        """Decoded address of a ``const_loc`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def lane_address(self) -> LaneAddress:
        """Decoded address of a ``const_lane`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def zone_address(self) -> ZoneAddress:
        """Decoded address of a ``const_zone`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def type_tag(self) -> int:
        """Type tag attribute of a ``new_array`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def dim0(self) -> int:
        """First dimension of a ``new_array`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def dim1(self) -> int:
        """Second dimension of a ``new_array`` instruction (0 for 1-D).

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def ndims(self) -> int:
        """Number of index dimensions of a ``get_item`` instruction.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def local_index(self) -> int:
        """Local slot a ``load`` or ``store`` instruction names.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def value_type(self) -> ValueType:
        """Type a ``load`` or ``store`` instruction names, spelled as in the
        text format.

        Raises:
            RuntimeError: If called on any other opcode.
        """
        ...

    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...

# ── Program ──

@final
class Program:
    """A bytecode program consisting of a version and instruction sequence.

    Programs can be constructed directly, parsed from vihaco's ``sst v1``
    text container, or deserialized from its ``VHBC`` binary container.

    Args:
        version (tuple[int, int]): Program version as ``(major, minor)``.
        instructions (list[Instruction]): Instructions in execution order.
    """

    def __init__(
        self, version: tuple[int, int], instructions: list[Instruction]
    ) -> None: ...
    @staticmethod
    def from_text(source: str) -> Program:
        """Parse a program from SST text assembly format.

        Args:
            source (str): SST text assembly source.

        Returns:
            Program: The parsed program.

        Raises:
            ParseError: If the source text is malformed.
        """
        ...

    def to_text(self) -> str:
        """Serialize the program to SST text assembly format.

        Returns:
            str: The SST text representation.
        """
        ...

    @staticmethod
    def from_binary(data: bytes) -> Program:
        """Deserialize a program from vihaco's ``VHBC`` binary container.

        Args:
            data (bytes): Raw ``VHBC`` container bytes.

        Returns:
            Program: The deserialized program.

        Raises:
            ProgramError: If the binary data is malformed.
        """
        ...

    def to_binary(self) -> bytes:
        """Serialize the program to vihaco's ``VHBC`` binary container.

        Returns:
            bytes: The ``VHBC`` container bytes.

        Raises:
            ProgramError: If an instruction has no encodable form. Today
                that is only a runtime label, whose identifier means
                nothing outside the parse that produced it.
        """
        ...

    def validate(
        self,
        arch: Optional[ArchSpec] = None,
        stack: bool = False,
    ) -> None:
        """Validate the program.

        Structural validation always runs. With ``arch``, also validates
        addresses and capabilities. With ``stack=True``, runs stack type
        simulation.

        Args:
            arch (Optional[ArchSpec]): Architecture spec for address validation.
            stack (bool): Whether to run stack type simulation. Default: False.

        Raises:
            ValidationError: With ``.errors`` list containing individual
                error subclass instances.
        """
        ...

    @property
    def version(self) -> tuple[int, int]:
        """Program version as ``(major, minor)``."""
        ...

    @property
    def entry_parameters(self) -> list[ValueType]:
        """The entry point's declared parameter types, spelled as in the text
        format. Empty when it takes none, or the program has no entry point."""
        ...

    @property
    def instructions(self) -> list[Instruction]:
        """Instructions in execution order."""
        ...

    def __repr__(self) -> str: ...
    def __len__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

# ── Starlark DSL sidecar ──
#
# Move Policy DSL and Target Generator DSL surfaces. Sidecars to the typed
# solver surface and the target generator infrastructure — keeps DSL-specific kwargs and
# fields off the strategy/result types, so the existing surface stays
# stable. See the project's `policies/primer.md` for the Starlark API.

@final
class PolicySolveResult:
    """Result of a Move Policy DSL solve.

    Sidecar to ``SolveResult`` — DSL solves never populate strategy-only
    fields like ``cost``, ``deadlocks``, or ``entropy_trace``.
    """

    @property
    def status(self) -> str:
        """Native status mirror: ``"solved"``, ``"unsolvable"``, or ``"budget_exceeded"``.

        Provided for compatibility with strategy-based call sites; prefer
        ``policy_status`` to inspect the full DSL terminal state.
        """
        ...

    @property
    def policy_file(self) -> str:
        """Echo of the ``.star`` policy file path."""
        ...

    @property
    def policy_params(self) -> str:
        """JSON-encoded echo of the ``policy_params`` dict.

        Use ``json.loads(result.policy_params)`` to recover the dict.
        """
        ...

    @property
    def policy_status(self) -> str:
        """Full DSL terminal status string.

        Possible values: ``"solved"``, ``"unsolvable"``, ``"budget_exhausted"``,
        ``"timeout"``, ``"fallback: <detail>"``, ``"syntax_error: <detail>"``,
        ``"runtime_error: <detail>"``, ``"schema_error: <field>"``,
        ``"bad_policy: <detail>"``, ``"starlark_budget"``, ``"starlark_oom"``.
        """
        ...

    @property
    def move_layers(self) -> list[list[tuple[int, int, int, int, int, int]]]:
        """Move layers as ``(direction, move_type, zone_id, word_id, site_id, bus_id)`` tuples."""
        ...

    @property
    def goal_config(self) -> dict[int, LocationAddress]:
        """Final qubit configuration after applying ``move_layers``."""
        ...

    @property
    def nodes_expanded(self) -> int:
        """Number of nodes expanded by the DSL kernel."""
        ...

    def __repr__(self) -> str: ...

@final
class PolicyRunner:
    """Reusable Move Policy DSL runner.

    Sidecar to ``TargetSolver``. Construct once from an architecture spec
    (JSON string or ``ArchSpec``); then call ``solve(...)`` for each move
    synthesis problem with a ``.star`` policy.

    Args:
        arch_spec_json: ArchSpec serialized to a JSON string. Use
            ``PolicyRunner.from_arch_spec(arch)`` to construct from a native
            ``ArchSpec`` instead.

    Raises:
        ValueError: If the arch spec is invalid.
    """

    def __init__(self, arch_spec_json: str) -> None: ...
    @staticmethod
    def from_arch_spec(arch: ArchSpec) -> PolicyRunner: ...
    def solve(
        self,
        initial: dict[int, LocationAddress],
        target: dict[int, LocationAddress],
        blocked: list[LocationAddress],
        policy_path: str,
        *,
        policy_params: dict[str, object] | None = None,
        max_expansions: int | None = None,
        timeout_s: float | None = None,
    ) -> PolicySolveResult:
        """Solve a move synthesis problem using a ``.star`` policy.

        Args:
            initial: Mapping of qubit_id to LocationAddress for starting positions.
            target: Mapping of qubit_id to LocationAddress for desired positions.
            blocked: List of LocationAddress for immovable obstacle locations.
            policy_path: Path to a ``.star`` Move Policy DSL file.
            policy_params: Optional free-form dict echoed into the result's
                ``policy_params`` field (JSON-encoded string).
            max_expansions: Optional limit on kernel node expansions
                (defaults to 100_000).
            timeout_s: Optional wall-clock time limit (seconds) for the kernel.

        Returns:
            PolicySolveResult with the policy terminal state, move layers,
            goal configuration, and expansion count.

        If ``initial`` or ``target`` names a location the architecture does
        not have, the policy is not run and the status is ``"unsolvable"``.
        """
        ...

    def __repr__(self) -> str: ...

@final
class TargetPolicyRunner:
    """Reusable runner that wraps a parsed ``.star`` target-generator policy.

    Constructed once per (policy file, ArchSpec) pair. Each ``generate(...)``
    call invokes the policy's ``generate(ctx, lib)`` function, validates each
    candidate against architecture invariants (qubit coverage, location
    validity, CZ-blockade pair invariant), and returns the validated
    candidates as a list of qubit-id → location dicts.

    Args:
        policy_path: Path to a ``.star`` Target Generator DSL file.
        arch_spec: Native ``ArchSpec`` (e.g. from ``Python ArchSpec._inner``).
            The runner builds an internal ``LaneIndex`` from it.

    Raises:
        ValueError: If the policy file is missing or fails to parse.
    """

    def __init__(self, policy_path: str, arch_spec: ArchSpec) -> None: ...
    def generate(
        self,
        placement: dict[int, LocationAddress],
        controls: list[int],
        targets: list[int],
        lookahead_cz_layers: list[tuple[list[int], list[int]]],
        cz_stage_index: int,
        policy_params: dict[str, object] | None = None,
    ) -> list[dict[int, LocationAddress]]:
        """Run the policy's ``generate(ctx, lib)`` and validate each candidate.

        Args:
            placement: Current qubit positions (qid → LocationAddress).
            controls: Control qubit IDs for this CZ stage.
            targets: Target qubit IDs for this CZ stage.
            lookahead_cz_layers: Future CZ layers as ``(controls, targets)``
                pairs. Empty list if no lookahead is wired.
            cz_stage_index: 0-based index of the current CZ stage (for tracing).
            policy_params: Optional free-form params dict made available to
                the policy. Echoed only; the kernel does not interpret it.

        Returns:
            List of candidate target placements in policy-defined order. Each
            candidate is a dict mapping every qid in ``placement`` to its
            target location. An empty list signals "defer to fallback".

        Raises:
            ValueError: If the policy returns a malformed shape, references an
                unknown CZ partner, or any candidate fails validation.
        """
        ...
