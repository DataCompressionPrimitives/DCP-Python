"""Pose-space deformation matrix blending and point transformation helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError

_MATRIX_ENTRIES = 16


class PoseSpaceDeformation:
    """Stateless helpers for blending matrices and transforming points."""

    MATRIX_ENTRIES = _MATRIX_ENTRIES

    @staticmethod
    def blend_matrices(matrices: Sequence[Sequence[float]], weights: Sequence[float]) -> tuple[float, ...]:
        """Return the normalized weighted sum of 4x4 pose matrices."""

        if matrices is None or weights is None or len(matrices) == 0 or len(matrices) != len(weights):
            raise InvalidArgumentError("Matrices and weights must be non-empty and equal length.")
        total_weight = 0.0
        for index in range(len(matrices)):
            matrix = matrices[index]
            if matrix is None or len(matrix) != _MATRIX_ENTRIES:
                raise InvalidArgumentError(f"Pose matrices must contain {_MATRIX_ENTRIES} entries.")
            weight = weights[index]
            if not math.isfinite(weight) or weight < 0.0:
                raise InvalidArgumentError("Pose weights must be finite and non-negative.")
            total_weight += weight
        if total_weight <= 0.0:
            raise InvalidArgumentError("Pose weight sum must be positive.")
        blended = [0.0] * _MATRIX_ENTRIES
        for entry in range(_MATRIX_ENTRIES):
            total = 0.0
            for index in range(len(matrices)):
                matrix = matrices[index]
                value = matrix[entry]
                if not math.isfinite(value):
                    raise InvalidArgumentError("Pose matrix entries must be finite.")
                total += value * (weights[index] / total_weight)
            blended[entry] = total
        return tuple(blended)

    @staticmethod
    def transform_point(matrix: Sequence[float], x: float, y: float, z: float) -> tuple[float, float, float]:
        """Transform a point by a row-major 4x4 matrix with homogeneous divide."""

        if matrix is None or len(matrix) != _MATRIX_ENTRIES:
            raise InvalidArgumentError(f"Pose matrix must contain {_MATRIX_ENTRIES} entries.")
        w = matrix[12] * x + matrix[13] * y + matrix[14] * z + matrix[15]
        if w == 0.0:
            raise InvalidArgumentError("Point transforms to w=0.")
        return (
            (matrix[0] * x + matrix[1] * y + matrix[2] * z + matrix[3]) / w,
            (matrix[4] * x + matrix[5] * y + matrix[6] * z + matrix[7]) / w,
            (matrix[8] * x + matrix[9] * y + matrix[10] * z + matrix[11]) / w,
        )

    @staticmethod
    def identity() -> tuple[float, ...]:
        """Return the 4x4 identity matrix in row-major order."""

        return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
