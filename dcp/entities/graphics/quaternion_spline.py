"""Unit-quaternion spherical linear interpolation for rotation splines."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError

_COMPONENTS = 4
_LINEAR_BLEND_THRESHOLD = 0.9995


class QuaternionSpline:
    """Stateless quaternion interpolation helpers."""

    @staticmethod
    def _normalize(quaternion: Sequence[float]) -> tuple[float, float, float, float]:
        norm = 0.0
        for component in quaternion:
            if not math.isfinite(component):
                raise InvalidArgumentError("Quaternion components must be finite.")
            norm += component * component
        if norm == 0.0:
            raise InvalidArgumentError("Quaternion must have non-zero norm.")
        length = math.sqrt(norm)
        return (
            quaternion[0] / length,
            quaternion[1] / length,
            quaternion[2] / length,
            quaternion[3] / length,
        )

    @staticmethod
    def _normalize_result(quaternion: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return QuaternionSpline._normalize(quaternion)

    @staticmethod
    def slerp(start: Sequence[float], end: Sequence[float], t: float) -> tuple[float, float, float, float]:
        """Interpolate between two unit quaternions on the shortest arc."""

        if start is None or end is None or len(start) != _COMPONENTS or len(end) != _COMPONENTS:
            raise InvalidArgumentError(f"Quaternions must be {_COMPONENTS}-element arrays.")
        if not (t >= 0.0) or not (t <= 1.0):
            raise InvalidArgumentError("Interpolation parameter must be in [0, 1].")
        a = QuaternionSpline._normalize(start)
        b = QuaternionSpline._normalize(end)
        dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        clamped_dot = max(-1.0, min(1.0, dot))
        adjusted = (-b[0], -b[1], -b[2], -b[3]) if clamped_dot < 0.0 else b
        adjacency = abs(clamped_dot)
        if adjacency > _LINEAR_BLEND_THRESHOLD:
            result = (
                a[0] + t * (adjusted[0] - a[0]),
                a[1] + t * (adjusted[1] - a[1]),
                a[2] + t * (adjusted[2] - a[2]),
                a[3] + t * (adjusted[3] - a[3]),
            )
            return QuaternionSpline._normalize_result(result)
        theta = math.acos(clamped_dot)
        sin_theta = math.sin(theta)
        weight_a = math.sin((1.0 - t) * theta) / sin_theta
        weight_b = math.sin(t * theta) / sin_theta
        result = (
            weight_a * a[0] + weight_b * adjusted[0],
            weight_a * a[1] + weight_b * adjusted[1],
            weight_a * a[2] + weight_b * adjusted[2],
            weight_a * a[3] + weight_b * adjusted[3],
        )
        return QuaternionSpline._normalize_result(result)
