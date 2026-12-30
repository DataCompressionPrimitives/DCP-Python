"""Perceptual frequency weights and masking-threshold hooks for lossy quantizers."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError


class PerceptualWeights:
    """Immutable positive perceptual weights indexed by frequency bin."""

    def __init__(self, weights: Sequence[float] | None) -> None:
        if weights is None or len(weights) == 0:
            raise InvalidArgumentError("Weights must not be null or empty.")
        validated: list[float] = []
        for weight_value in weights:
            value = float(weight_value)
            if not (value > 0.0) or math.isinf(value) or math.isnan(value):
                raise InvalidArgumentError("Perceptual weights must be positive and finite.")
            validated.append(value)
        self._weights = tuple(validated)

    @classmethod
    def linear(
        cls,
        bin_count: int,
        low_frequency_weight: float,
        high_frequency_weight: float,
    ) -> PerceptualWeights:
        """Create linearly interpolated weights from low to high frequency."""

        if bin_count < 1:
            raise InvalidArgumentError("Bin count must be positive.")
        if (
            not (low_frequency_weight > 0.0)
            or not (high_frequency_weight > 0.0)
            or math.isinf(low_frequency_weight)
            or math.isinf(high_frequency_weight)
        ):
            raise InvalidArgumentError("Endpoint weights must be positive and finite.")
        weights = [0.0] * bin_count
        for bin_index in range(bin_count):
            fraction = 0.0 if bin_count == 1 else bin_index / (bin_count - 1)
            weights[bin_index] = low_frequency_weight + fraction * (high_frequency_weight - low_frequency_weight)
        return cls(weights)

    def __len__(self) -> int:
        return len(self._weights)

    def __iter__(self) -> Iterator[float]:
        return iter(self._weights)

    def __getitem__(self, index: int) -> float:
        return self.weight(index)

    def weight(self, bin_index: int) -> float:
        """Return the weight for ``bin_index``."""

        if bin_index < 0 or bin_index >= len(self._weights):
            raise IndexOutOfBoundsError(f"Perceptual bin out of range: {bin_index}")
        return self._weights[bin_index]

    def masking_threshold(self, bin_index: int, base_threshold: float) -> float:
        """Return the masking threshold ``base_threshold / weight`` for a bin."""

        return base_threshold / self.weight(bin_index)

    def apply(self, coefficients: Sequence[float] | None) -> list[float]:
        """Multiply every coefficient by its perceptual weight."""

        if coefficients is None:
            raise InvalidArgumentError("Coefficients must not be null.")
        if len(coefficients) != len(self._weights):
            raise InvalidArgumentError("Coefficient count does not match perceptual weights.")
        return [coefficients[index] * self._weights[index] for index in range(len(self._weights))]

    def inverse(self, weighted_coefficients: Sequence[float] | None) -> list[float]:
        """Divide weighted coefficients by their perceptual weights."""

        if weighted_coefficients is None:
            raise InvalidArgumentError("Coefficients must not be null.")
        if len(weighted_coefficients) != len(self._weights):
            raise InvalidArgumentError("Coefficient count does not match perceptual weights.")
        return [weighted_coefficients[index] / self._weights[index] for index in range(len(self._weights))]


__all__ = ["PerceptualWeights"]
