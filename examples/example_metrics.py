"""Shared reconstruction quality metrics used by runnable coding examples."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


def psnr(original: Sequence[int], reconstructed: Sequence[int]) -> float:
    """Return the peak signal-to-noise ratio of two 8-bit image arrays."""

    if original is None or reconstructed is None:
        raise InvalidArgumentError("Image arrays must not be null.")
    if len(original) != len(reconstructed):
        raise InvalidArgumentError("Image sizes must match.")
    if len(original) == 0:
        return math.nan
    error = 0.0
    for index in range(len(original)):
        difference = float(original[index] - reconstructed[index])
        error += difference * difference
    mean_squared_error = error / len(original)
    if mean_squared_error == 0.0:
        return math.inf
    return 10.0 * math.log10((255.0 * 255.0) / mean_squared_error)


def snr(original: Sequence[int], reconstructed: Sequence[int]) -> float:
    """Return the signal-to-noise ratio in decibels of two audio arrays."""

    if original is None or reconstructed is None:
        raise InvalidArgumentError("Audio arrays must not be null.")
    if len(original) != len(reconstructed):
        raise InvalidArgumentError("Audio sizes must match.")
    signal = 0.0
    noise = 0.0
    for index in range(len(original)):
        original_value = float(original[index])
        difference = float(original[index] - reconstructed[index])
        signal += original_value * original_value
        noise += difference * difference
    if noise == 0.0:
        return math.inf
    return 10.0 * math.log10(signal / noise)


def relative_error(expected: Sequence[float], actual: Sequence[float]) -> float:
    """Return the L2 relative error between two vectors."""

    if expected is None or actual is None:
        raise InvalidArgumentError("Vector arrays must not be null.")
    if len(expected) != len(actual):
        raise InvalidArgumentError("Vector sizes must match.")
    error_squared = 0.0
    signal_squared = 0.0
    for index in range(len(expected)):
        expected_value = float(expected[index])
        difference = expected_value - float(actual[index])
        error_squared += difference * difference
        signal_squared += expected_value * expected_value
    if signal_squared == 0.0:
        return 0.0
    return math.sqrt(error_squared / signal_squared)


__all__ = ["psnr", "relative_error", "snr"]
