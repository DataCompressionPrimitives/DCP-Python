"""Orthonormal DCT-II and inverse DCT-II transforms for one- and two-dimensional blocks."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


def forward(samples: Sequence[float]) -> list[float]:
    """Return the orthonormal DCT-II of ``samples``."""

    if samples is None:
        raise InvalidArgumentError("Input must not be null.")
    size = len(samples)
    output = [0.0] * size
    if size == 0:
        return output
    zero_scale = math.sqrt(1.0 / size)
    scale = math.sqrt(2.0 / size)
    for k in range(size):
        total = 0.0
        for n in range(size):
            total += samples[n] * math.cos((math.pi * (n + 0.5) * k) / size)
        output[k] = total * (zero_scale if k == 0 else scale)
    return output


def inverse(coefficients: Sequence[float]) -> list[float]:
    """Return the inverse DCT-II of ``coefficients``."""

    if coefficients is None:
        raise InvalidArgumentError("Coefficients must not be null.")
    size = len(coefficients)
    output = [0.0] * size
    if size == 0:
        return output
    zero_scale = math.sqrt(1.0 / size)
    scale = math.sqrt(2.0 / size)
    for n in range(size):
        total = coefficients[0] * zero_scale
        for k in range(1, size):
            total += coefficients[k] * scale * math.cos((math.pi * (n + 0.5) * k) / size)
        output[n] = total
    return output


def forward_2d(block: Sequence[float], size: int) -> list[float]:
    """Return the two-dimensional DCT-II of a square row-major ``block``."""

    validate_block(block, size)
    temp = [0.0] * len(block)
    for y in range(size):
        row = list(block[y * size : (y + 1) * size])
        temp[y * size : (y + 1) * size] = forward(row)
    result = [0.0] * len(block)
    for x in range(size):
        column = [temp[y * size + x] for y in range(size)]
        transformed_column = forward(column)
        for y in range(size):
            result[y * size + x] = transformed_column[y]
    return result


def inverse_2d(coefficients: Sequence[float], size: int) -> list[float]:
    """Return the two-dimensional inverse DCT-II of a square ``coefficients`` block."""

    validate_block(coefficients, size)
    temp = [0.0] * len(coefficients)
    for y in range(size):
        row = list(coefficients[y * size : (y + 1) * size])
        temp[y * size : (y + 1) * size] = inverse(row)
    result = [0.0] * len(coefficients)
    for x in range(size):
        column = [temp[y * size + x] for y in range(size)]
        inverse_column = inverse(column)
        for y in range(size):
            result[y * size + x] = inverse_column[y]
    return result


def validate_block(block: Sequence[float], size: int) -> None:
    """Validate that ``block`` is a square row-major matrix of ``size`` by ``size``."""

    if block is None or size < 1 or len(block) != size * size:
        raise InvalidArgumentError("Invalid DCT block dimensions.")


__all__ = ["forward", "forward_2d", "inverse", "inverse_2d", "validate_block"]
