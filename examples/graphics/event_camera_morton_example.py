"""Sparse event-camera stream with Morton ordering and quadtree timestamp deltas."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.bit import Bit
from dcp.entities.graphics import Morton3D
from dcp.entities.primitives import Base128Varint
from dcp.entities.specialized.event_camera_quadtree import Event
from dcp.entities.specialized.event_camera_quadtree import Result as QuadtreeResult
from dcp.entities.specialized.event_camera_quadtree import decode as decode_events
from dcp.entities.specialized.event_camera_quadtree import encode as encode_events
from dcp.io.impl import ByteArrayBitOutputStream

WIDTH = 64
HEIGHT = 64
EVENT_COUNT = 512
PREFIX_EVENTS = 64
MINIMUM_BLOCK = 4
MAXIMUM_BLOCK = 32
TIME_RESOLUTION_BITS = 10
RAW_BYTES_PER_EVENT = 4 * 2 + 8 + 1
EVENT_CLUSTERS = 4
CLUSTER_SPACING = 12
CLUSTER_JITTER = 3
TIME_STEP = 4


@dataclass(frozen=True)
class Result:
    """Summary of Morton ordering and quadtree encoding for synthetic events."""

    event_count: int
    block_count: int
    temporal_prefix_distance: float
    morton_prefix_distance: float
    raw_bytes: int
    encoded_bytes: int
    round_trip: bool


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def generate_events() -> list[Event]:
    """Generate a deterministic sparse event stream with moving spatial clusters."""

    events: list[Event] = []
    jitter = CLUSTER_JITTER * 2 + 1
    for index in range(EVENT_COUNT):
        cluster = index % EVENT_CLUSTERS
        drift = index // 32
        center_x = (CLUSTER_SPACING + cluster * CLUSTER_SPACING + drift) % WIDTH
        center_y = (18 + ((cluster * 11) % 24) + drift // 2) % HEIGHT
        x = _clamp(center_x + ((index * 7) % jitter) - CLUSTER_JITTER, 0, WIDTH - 1)
        y = _clamp(center_y + ((index * 11) % jitter) - CLUSTER_JITTER, 0, HEIGHT - 1)
        timestamp = index * TIME_STEP + ((index * 13) % 5)
        events.append(Event(x, y, timestamp, (index & 1) == 0))
    return events


def morton_order(events: Sequence[Event]) -> list[Event]:
    """Order events by the Morton code of quantized ``(x, y, time)`` coordinates."""

    maximum_timestamp = 0
    for event in events:
        maximum_timestamp = max(maximum_timestamp, event.timestamp)
    time_maximum = (1 << TIME_RESOLUTION_BITS) - 1
    x: list[int] = []
    y: list[int] = []
    time: list[int] = []
    for event in events:
        x.append(event.x)
        y.append(event.y)
        if maximum_timestamp == 0:
            time.append(0)
        else:
            time.append(_java_round(event.timestamp / maximum_timestamp * time_maximum))
    order = Morton3D.sort_order(x, y, time)
    return [events[index] for index in order]


def average_prefix_distance(events: Sequence[Event]) -> float:
    """Average Manhattan spatial step over the first ``PREFIX_EVENTS`` events."""

    limit = min(PREFIX_EVENTS, len(events))
    if limit < 2:
        return 0.0
    total = 0.0
    for index in range(1, limit):
        total += float(abs(events[index].x - events[index - 1].x)) + float(abs(events[index].y - events[index - 1].y))
    return total / (limit - 1)


def same_event_multiset(expected: Sequence[Event], actual: Sequence[Event]) -> bool:
    """Return whether two event sequences contain the same events."""

    if len(expected) != len(actual):
        return False
    left = _sorted_copy(expected)
    right = _sorted_copy(actual)
    for first, second in zip(left, right):
        if (
            first.x != second.x
            or first.y != second.y
            or first.timestamp != second.timestamp
            or first.polarity != second.polarity
        ):
            return False
    return True


def _sorted_copy(events: Sequence[Event]) -> list[Event]:
    return sorted(events, key=lambda event: (event.timestamp, event.x, event.y))


def estimate_serialized_bytes(result: QuadtreeResult) -> int:
    """Estimate the serialized size of a quadtree result using base-128 varints."""

    output = ByteArrayBitOutputStream()
    Base128Varint.write_unsigned(output, result.width)
    Base128Varint.write_unsigned(output, result.height)
    Base128Varint.write_unsigned(output, result.minimum_block_size)
    Base128Varint.write_unsigned(output, result.maximum_block_size)
    Base128Varint.write_unsigned(output, result.block_count)
    Base128Varint.write_unsigned(output, result.event_count)
    for block in range(result.block_count):
        Base128Varint.write_unsigned(output, result.block_x[block])
        Base128Varint.write_unsigned(output, result.block_y[block])
        Base128Varint.write_unsigned(output, result.block_size[block])
        Base128Varint.write_unsigned(output, result.block_event_counts[block])
        Base128Varint.write_unsigned(output, result.block_first_timestamp[block])
    for index in range(result.event_count):
        Base128Varint.write_unsigned(output, result.event_x[index])
        Base128Varint.write_unsigned(output, result.event_y[index])
        Base128Varint.write_unsigned(output, result.timestamp_deltas[index])
        output.write_bit(Bit.TRUE if result.polarity[index] else Bit.FALSE)
    output.flush_bits()
    return len(output.to_bytes())


def run() -> Result:
    """Run the event-camera Morton coherence and quadtree round-trip demo."""

    events = generate_events()
    temporal = sorted(events, key=lambda event: event.timestamp)
    temporal_prefix_distance = average_prefix_distance(temporal)
    morton = morton_order(events)
    morton_prefix_distance = average_prefix_distance(morton)
    encoded = encode_events(morton, WIDTH, HEIGHT, MINIMUM_BLOCK, MAXIMUM_BLOCK)
    decoded = decode_events(encoded)
    round_trip = same_event_multiset(events, decoded)
    encoded_bytes = estimate_serialized_bytes(encoded)
    return Result(
        event_count=len(events),
        block_count=encoded.block_count,
        temporal_prefix_distance=temporal_prefix_distance,
        morton_prefix_distance=morton_prefix_distance,
        raw_bytes=len(events) * RAW_BYTES_PER_EVENT,
        encoded_bytes=encoded_bytes,
        round_trip=round_trip,
    )


__all__ = [
    "Result",
    "average_prefix_distance",
    "estimate_serialized_bytes",
    "generate_events",
    "morton_order",
    "run",
    "same_event_multiset",
]
