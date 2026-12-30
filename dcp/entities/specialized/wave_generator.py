"""Generates common periodic waveforms as double samples."""

from __future__ import annotations

import math

from dcp.errors import InvalidArgumentError


def generate_sine(samples: int, frequency: float, sample_rate: float, amplitude: float) -> list[float]:
    """Return ``samples`` sine samples."""

    _validate(samples, frequency, sample_rate)
    return [amplitude * math.sin(2.0 * math.pi * frequency * index / sample_rate) for index in range(samples)]


def generate_square(samples: int, frequency: float, sample_rate: float, amplitude: float) -> list[float]:
    """Return ``samples`` square-wave samples."""

    _validate(samples, frequency, sample_rate)
    result: list[float] = []
    for index in range(samples):
        raw = frequency * index / sample_rate
        phase = raw - math.floor(raw)
        result.append(amplitude if phase < 0.5 else -amplitude)
    return result


def generate_triangle(samples: int, frequency: float, sample_rate: float, amplitude: float) -> list[float]:
    """Return ``samples`` triangle-wave samples."""

    _validate(samples, frequency, sample_rate)
    result: list[float] = []
    for index in range(samples):
        phase = (frequency * index / sample_rate) % 1.0
        if phase < 0.0:
            phase += 1.0
        result.append(amplitude * (4.0 * phase - 1.0 if phase < 0.5 else 3.0 - 4.0 * phase))
    return result


def _validate(samples: int, frequency: float, sample_rate: float) -> None:
    if samples < 0:
        raise InvalidArgumentError(f"Samples cannot be negative: {samples}")
    if not (sample_rate > 0.0) or math.isinf(sample_rate):
        raise InvalidArgumentError("Sample rate must be positive and finite.")
    if math.isnan(frequency) or math.isinf(frequency):
        raise InvalidArgumentError("Frequency must be finite.")


__all__ = ["generate_sine", "generate_square", "generate_triangle"]
