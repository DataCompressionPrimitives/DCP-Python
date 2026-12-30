"""Orthonormal Walsh-Hadamard transform for power-of-two length signals."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


def forward(input_samples: Sequence[float]) -> list[float]:
    """Return the orthonormal Walsh-Hadamard transform of ``input_samples``."""

    return _transform(input_samples)


def inverse(input_samples: Sequence[float]) -> list[float]:
    """Return the inverse transform (identical to :func:`forward`)."""

    return _transform(input_samples)


def _transform(input_samples: Sequence[float]) -> list[float]:
    if input_samples is None:
        raise InvalidArgumentError("Input must not be null.")
    length = len(input_samples)
    if length == 0:
        return []
    if length & (length - 1):
        raise InvalidArgumentError(f"Hadamard length must be a power of two: {length}")
    result = list(input_samples)
    span = 1
    while span < length:
        for offset in range(0, length, span << 1):
            for index in range(span):
                first = result[offset + index]
                second = result[offset + index + span]
                result[offset + index] = first + second
                result[offset + index + span] = first - second
        span <<= 1
    normalization = math.sqrt(1.0 / length)
    for index in range(length):
        result[index] *= normalization
    return result


__all__ = ["forward", "inverse"]
