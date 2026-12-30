"""Simple low-pass deblocking filter across block boundaries for grayscale frames."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError


def _trunc_div(numerator: int, denominator: int) -> int:
    if numerator >= 0:
        return numerator // denominator
    return -((-numerator) // denominator)


def deblock(
    frame: list[int] | None,
    width: int,
    height: int,
    block_size: int,
    threshold: int,
) -> None:
    """Smooth pixels across block boundaries in place."""

    if frame is None or width <= 0 or height <= 0 or len(frame) != width * height:
        raise InvalidArgumentError("Invalid loop filter frame.")
    if block_size < 1:
        raise InvalidArgumentError("Block size must be positive.")
    if threshold <= 0:
        return
    for y in range(height):
        for x in range(block_size, width, block_size):
            left_index = y * width + x - 1
            right_index = y * width + x
            _smooth(frame, left_index, right_index, threshold)
    for y in range(block_size, height, block_size):
        for x in range(width):
            top_index = (y - 1) * width + x
            bottom_index = y * width + x
            _smooth(frame, top_index, bottom_index, threshold)


def _smooth(frame: list[int], first_index: int, second_index: int, threshold: int) -> None:
    first = frame[first_index]
    second = frame[second_index]
    if abs(first - second) <= threshold:
        frame[first_index] = _trunc_div(3 * first + second + 2, 4)
        frame[second_index] = _trunc_div(3 * second + first + 2, 4)


__all__ = ["deblock"]
