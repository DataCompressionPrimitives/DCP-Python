"""Reversible scanline predictors used by PNG-like delta filters."""

from __future__ import annotations

from enum import IntEnum

from dcp.entities.constants import MASK_32
from dcp.errors import InvalidArgumentError


class Filter(IntEnum):
    """Supported predictive filter functions."""

    NONE = 0
    SUB = 1
    UP = 2
    AVERAGE = 3
    PAETH = 4


NONE = int(Filter.NONE)
SUB = int(Filter.SUB)
UP = int(Filter.UP)
AVERAGE = int(Filter.AVERAGE)
PAETH = int(Filter.PAETH)


def predict(filter: int, left: int, up: int, up_left: int) -> int:
    """Return the predicted value for the requested scanline filter."""

    mode = int(filter)
    if mode == NONE:
        return 0
    if mode == SUB:
        return left
    if mode == UP:
        return up
    if mode == AVERAGE:
        return ((left + up) & MASK_32) >> 1
    if mode == PAETH:
        return paeth(left, up, up_left)
    raise InvalidArgumentError(f"Unknown predictive filter: {filter}")


def encode(filter: int, value: int, left: int, up: int, up_left: int) -> int:
    """Return the modulo-256 residual between ``value`` and its prediction."""

    return (value - predict(filter, left, up, up_left)) & 0xFF


def decode(filter: int, value: int, left: int, up: int, up_left: int) -> int:
    """Reconstruct a value from its modulo-256 residual and prediction."""

    return (value + predict(filter, left, up, up_left)) & 0xFF


def paeth(left: int, up: int, up_left: int) -> int:
    """Return the Paeth predictor among left, up and upper-left."""

    estimate = left + up - up_left
    left_distance = abs(estimate - left)
    up_distance = abs(estimate - up)
    up_left_distance = abs(estimate - up_left)
    if left_distance <= up_distance and left_distance <= up_left_distance:
        return left
    if up_distance <= up_left_distance:
        return up
    return up_left


__all__ = [
    "AVERAGE",
    "Filter",
    "NONE",
    "PAETH",
    "SUB",
    "UP",
    "decode",
    "encode",
    "paeth",
    "predict",
]
