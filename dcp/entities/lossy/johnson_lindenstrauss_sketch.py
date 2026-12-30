"""Seeded sparse-sign Johnson-Lindenstrauss sketching."""

from __future__ import annotations

import math
from typing import Sequence

from dcp.entities.constants import MASK_64
from dcp.entities.lossy._numeric import double_raw_bits, float_raw_bits, to_f32
from dcp.errors import InvalidArgumentError
from dcp.util import GAMMA, mix, to_unsigned_64


class JohnsonLindenstraussSketch:
    """Deterministic sparse-sign random projection sketches."""

    @staticmethod
    def sketch(
        vector: Sequence[float],
        dimensions: int,
        nonzeros_per_coordinate: int = 2,
        seed: int = GAMMA,
    ) -> list[float]:
        if vector is None:
            raise InvalidArgumentError("Vector must not be null.")
        JohnsonLindenstraussSketch._validate_dimensions(dimensions, nonzeros_per_coordinate)
        result = [0.0] * dimensions
        scale = 1.0 / math.sqrt(nonzeros_per_coordinate)
        for index, coordinate in enumerate(vector):
            value = 0 if coordinate == 0.0 else double_raw_bits(coordinate)
            state = mix(seed ^ mix(((index << 32) ^ value) & MASK_64))
            for nonzero in range(nonzeros_per_coordinate):
                state = mix(state + GAMMA + nonzero)
                bucket = to_unsigned_64(state) % dimensions
                sign = 1.0 if (to_unsigned_64(state) >> 63) & 1 == 0 else -1.0
                result[bucket] += coordinate * sign * scale
        return result

    @staticmethod
    def sketch_with_nonzeros(vector: Sequence[float], dimensions: int, nonzeros_per_coordinate: int) -> list[float]:
        return JohnsonLindenstraussSketch.sketch(vector, dimensions, nonzeros_per_coordinate)

    @staticmethod
    def sketch_with_seed(
        vector: Sequence[float],
        dimensions: int,
        nonzeros_per_coordinate: int,
        seed: int,
    ) -> list[float]:
        return JohnsonLindenstraussSketch.sketch(vector, dimensions, nonzeros_per_coordinate, seed)

    @staticmethod
    def sketch_f32(
        vector: Sequence[float],
        dimensions: int,
        nonzeros_per_coordinate: int = 2,
        seed: int = GAMMA,
    ) -> list[float]:
        if vector is None:
            raise InvalidArgumentError("Vector must not be null.")
        JohnsonLindenstraussSketch._validate_dimensions(dimensions, nonzeros_per_coordinate)
        result = [0.0] * dimensions
        scale = to_f32(1.0 / math.sqrt(nonzeros_per_coordinate))
        for index, raw_coordinate in enumerate(vector):
            coordinate = to_f32(float(raw_coordinate))
            value = 0 if coordinate == 0.0 else float_raw_bits(coordinate)
            state = mix(seed ^ mix(((index << 32) ^ value) & MASK_64))
            for nonzero in range(nonzeros_per_coordinate):
                state = mix(state + GAMMA + nonzero)
                bucket = to_unsigned_64(state) % dimensions
                sign = 1.0 if (to_unsigned_64(state) >> 63) & 1 == 0 else -1.0
                result[bucket] = to_f32(result[bucket] + to_f32(to_f32(coordinate * sign) * scale))
        return result

    @staticmethod
    def sketch_f32_with_nonzeros(vector: Sequence[float], dimensions: int, nonzeros_per_coordinate: int) -> list[float]:
        return JohnsonLindenstraussSketch.sketch_f32(vector, dimensions, nonzeros_per_coordinate)

    @staticmethod
    def sketch_f32_with_seed(
        vector: Sequence[float],
        dimensions: int,
        nonzeros_per_coordinate: int,
        seed: int,
    ) -> list[float]:
        return JohnsonLindenstraussSketch.sketch_f32(vector, dimensions, nonzeros_per_coordinate, seed)

    @staticmethod
    def _validate_dimensions(dimensions: int, nonzeros_per_coordinate: int) -> None:
        if dimensions <= 0:
            raise InvalidArgumentError(f"Sketch dimensions must be positive: {dimensions}")
        if nonzeros_per_coordinate <= 0:
            raise InvalidArgumentError(f"Nonzeros per coordinate must be positive: {nonzeros_per_coordinate}")
