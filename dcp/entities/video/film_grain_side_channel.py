"""Autoregressive film-grain parameter side-channel state."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.entities.constants import MAXIMUM_SYMBOL_VALUE
from dcp.errors import InvalidArgumentError
from dcp.util import GAMMA, mix, to_unsigned_64

_MAXIMUM_PARAMETER = MAXIMUM_SYMBOL_VALUE
_SAMPLE_BIAS = 128
_NOISE_SHIFT = 56
_FIXED_POINT_SHIFT = 8


@dataclass(frozen=True)
class FilmGrainSideChannel:
    """Deterministic 8-bit grain generator driven by compact side parameters."""

    intensity: int
    correlation: int
    seed: int

    def __post_init__(self) -> None:
        if self.intensity < 0 or self.intensity > _MAXIMUM_PARAMETER:
            raise InvalidArgumentError(f"Intensity must be in range 0-{_MAXIMUM_PARAMETER}.")
        if self.correlation < 0 or self.correlation > _MAXIMUM_PARAMETER:
            raise InvalidArgumentError(f"Correlation must be in range 0-{_MAXIMUM_PARAMETER}.")

    def generate(self, sample_count: int) -> list[int]:
        """Generate ``sample_count`` correlated 8-bit grain samples."""

        if sample_count < 0:
            raise InvalidArgumentError("Sample count must be non-negative.")
        samples = [0] * sample_count
        state = GAMMA if self.seed == 0 else self.seed
        previous = 0
        for index in range(sample_count):
            state = mix(state)
            noise = ((to_unsigned_64(state) >> _NOISE_SHIFT) & _MAXIMUM_PARAMETER) - _SAMPLE_BIAS
            correlated = (
                previous * self.correlation + noise * (_MAXIMUM_PARAMETER - self.correlation)
            ) >> _FIXED_POINT_SHIFT
            samples[index] = max(
                0,
                min(
                    _MAXIMUM_PARAMETER,
                    _SAMPLE_BIAS + ((correlated * self.intensity) >> _FIXED_POINT_SHIFT),
                ),
            )
            previous = correlated
        return samples
