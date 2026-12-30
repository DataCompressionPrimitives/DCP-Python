"""Event-camera quadtree grouping with per-block timestamp-delta compression."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.specialized.quadtree import Block, partition
from dcp.errors import InvalidArgumentError
from dcp.util import to_signed_64


@dataclass(frozen=True)
class Event:
    """An immutable event-camera sample."""

    x: int
    y: int
    timestamp: int
    polarity: bool


@dataclass(frozen=True)
class Result:
    """An immutable quadtree-grouped event stream."""

    width: int
    height: int
    minimum_block_size: int
    maximum_block_size: int
    block_x: tuple[int, ...]
    block_y: tuple[int, ...]
    block_size: tuple[int, ...]
    block_event_counts: tuple[int, ...]
    block_first_timestamp: tuple[int, ...]
    event_x: tuple[int, ...]
    event_y: tuple[int, ...]
    timestamp_deltas: tuple[int, ...]
    polarity: tuple[bool, ...]

    @property
    def block_count(self) -> int:
        """Return the number of quadtree blocks."""

        return len(self.block_x)

    @property
    def event_count(self) -> int:
        """Return the number of events."""

        return len(self.event_x)


def encode(
    events: Sequence[Event] | None,
    width: int,
    height: int,
    minimum_block_size: int,
    maximum_block_size: int,
) -> Result:
    """Group events into quadtree leaves and encode per-block timestamp deltas."""

    if events is None:
        raise InvalidArgumentError("Events must not be null.")
    for event in events:
        if event is None:
            raise InvalidArgumentError("Event must not be null.")
        if event.x < 0 or event.x >= width or event.y < 0 or event.y >= height:
            raise InvalidArgumentError("Event coordinates are outside the sensor.")
    blocks = partition(
        width,
        height,
        minimum_block_size,
        maximum_block_size,
        lambda block: _contains_event(events, block),
    )
    assigned: list[list[Event]] = [[] for _ in blocks]
    for event in events:
        block_index = _find_block(blocks, event.x, event.y)
        if block_index < 0:
            raise InvalidArgumentError("No quadtree block contains an event.")
        assigned[block_index].append(event)

    block_x = [0] * len(blocks)
    block_y = [0] * len(blocks)
    block_sizes = [0] * len(blocks)
    counts = [0] * len(blocks)
    first_timestamps = [0] * len(blocks)
    event_x = [0] * len(events)
    event_y = [0] * len(events)
    deltas = [0] * len(events)
    polarities = [False] * len(events)
    write = 0
    for block_index, definition in enumerate(blocks):
        block_x[block_index] = definition.x
        block_y[block_index] = definition.y
        block_sizes[block_index] = definition.size
        block_events = assigned[block_index]
        block_events.sort(key=lambda event: event.timestamp)
        counts[block_index] = len(block_events)
        if not block_events:
            continue
        first_timestamps[block_index] = block_events[0].timestamp
        previous = 0
        for event in block_events:
            event_x[write] = event.x
            event_y[write] = event.y
            deltas[write] = to_signed_64(event.timestamp - previous)
            polarities[write] = event.polarity
            previous = event.timestamp
            write += 1
    return Result(
        width,
        height,
        minimum_block_size,
        maximum_block_size,
        tuple(block_x),
        tuple(block_y),
        tuple(block_sizes),
        tuple(counts),
        tuple(first_timestamps),
        tuple(event_x),
        tuple(event_y),
        tuple(deltas),
        tuple(polarities),
    )


def decode(result: Result | None) -> list[Event]:
    """Restore timestamp-ordered events grouped by their quadtree blocks."""

    if result is None:
        raise InvalidArgumentError("Result must not be null.")
    events: list[Event] = []
    read = 0
    for block_index in range(result.block_count):
        timestamp = 0
        for _ in range(result.block_event_counts[block_index]):
            timestamp = to_signed_64(timestamp + result.timestamp_deltas[read])
            events.append(
                Event(
                    result.event_x[read],
                    result.event_y[read],
                    timestamp,
                    result.polarity[read],
                )
            )
            read += 1
    return events


def _contains_event(events: Sequence[Event], block: Block) -> bool:
    for event in events:
        if (
            event.x >= block.x
            and event.x < block.x + block.size
            and event.y >= block.y
            and event.y < block.y + block.size
        ):
            return True
    return False


def _find_block(blocks: Sequence[Block], x: int, y: int) -> int:
    for index, block in enumerate(blocks):
        if x >= block.x and x < block.x + block.size and y >= block.y and y < block.y + block.size:
            return index
    return -1


__all__ = ["Event", "Result", "decode", "encode"]
