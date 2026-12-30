"""Find the dominant background byte and foreground positions in a frame."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike


def find_background_value(data: BytesLike | None) -> int:
    """Return the most frequent byte value (0-255); lower values win ties."""

    if data is None or len(data) == 0:
        raise InvalidArgumentError("Data must not be empty.")
    raw = bytes(data)
    counts = [0] * 256
    for value in raw:
        counts[value] += 1
    best_value = 0
    for symbol in range(1, 256):
        if counts[symbol] > counts[best_value]:
            best_value = symbol
    return best_value


def count_background(data: BytesLike | None, background: int) -> int:
    """Return how many bytes in ``data`` equal ``background``."""

    if data is None:
        raise InvalidArgumentError("Data must not be null.")
    target = background & 0xFF
    return sum(1 for value in bytes(data) if value == target)


def find_foreground_indices(data: BytesLike | None, background: int) -> list[int]:
    """Return the indices of bytes in ``data`` that differ from ``background``."""

    if data is None:
        raise InvalidArgumentError("Data must not be null.")
    target = background & 0xFF
    return [index for index, value in enumerate(bytes(data)) if value != target]


__all__ = ["count_background", "find_background_value", "find_foreground_indices"]
