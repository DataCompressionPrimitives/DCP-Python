"""Simple intra prediction modes for square grayscale blocks."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

from dcp.errors import InvalidArgumentError


class Mode(IntEnum):
    """Supported intra prediction modes."""

    DC = 0
    PLANAR = 1
    VERTICAL = 2
    HORIZONTAL = 3


DC = Mode.DC
PLANAR = Mode.PLANAR
VERTICAL = Mode.VERTICAL
HORIZONTAL = Mode.HORIZONTAL
MODE_COUNT = 4


def _trunc_div(numerator: int, denominator: int) -> int:
    if numerator >= 0:
        return numerator // denominator
    return -((-numerator) // denominator)


def predict(
    frame: Sequence[int] | None,
    width: int,
    height: int,
    x: int,
    y: int,
    block_size: int,
    mode: int,
    fallback: int,
) -> list[int]:
    """Predict a square block from the reconstructed pixels above and to the left."""

    if frame is None or width <= 0 or height <= 0 or len(frame) != width * height:
        raise InvalidArgumentError("Invalid intra prediction frame.")
    if block_size < 1 or x < 0 or y < 0 or x + block_size > width or y + block_size > height:
        raise InvalidArgumentError("Invalid intra prediction block bounds.")
    mode_value = int(mode)
    if mode_value < 0 or mode_value >= MODE_COUNT:
        raise InvalidArgumentError(f"Unknown intra prediction mode: {mode}")

    prediction = [0] * (block_size * block_size)
    top = [0] * block_size
    left = [0] * block_size
    has_top = False
    has_left = False
    total = 0
    count = 0
    if y > 0:
        has_top = True
        for index in range(block_size):
            top[index] = frame[(y - 1) * width + x + index]
            total += top[index]
            count += 1
    if x > 0:
        has_left = True
        for index in range(block_size):
            left[index] = frame[(y + index) * width + x - 1]
            total += left[index]
            count += 1
    dc = fallback if count == 0 else _trunc_div(total + count // 2, count)

    for row in range(block_size):
        for column in range(block_size):
            if mode_value == DC:
                value = dc
            elif mode_value == PLANAR:
                if has_top and has_left:
                    value = _trunc_div(top[column] + left[row], 2)
                elif has_top:
                    value = top[column]
                elif has_left:
                    value = left[row]
                else:
                    value = fallback
            elif mode_value == VERTICAL:
                value = top[column] if has_top else fallback
            elif mode_value == HORIZONTAL:
                value = left[row] if has_left else fallback
            else:
                raise InvalidArgumentError(f"Unknown intra prediction mode: {mode}")
            prediction[row * block_size + column] = max(0, min(255, value))
    return prediction


__all__ = [
    "DC",
    "HORIZONTAL",
    "MODE_COUNT",
    "Mode",
    "PLANAR",
    "VERTICAL",
    "predict",
]
