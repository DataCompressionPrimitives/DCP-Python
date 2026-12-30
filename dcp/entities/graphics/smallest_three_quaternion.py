"""Smallest-three quaternion packing into 32 bits."""

from __future__ import annotations

import math

from dcp.errors import InvalidArgumentError

COMPONENT_BITS = 10
_COMPONENT_MASK = (1 << COMPONENT_BITS) - 1
_COMPONENT_MAX = 1.0 / math.sqrt(2.0)


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


def _to_signed_32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def _validate_finite(x: float, y: float, z: float, w: float) -> None:
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        raise InvalidArgumentError("Quaternion components must be finite.")


def _quantize(value: float) -> int:
    clamped = max(-_COMPONENT_MAX, min(_COMPONENT_MAX, value))
    normalized = (clamped + _COMPONENT_MAX) / (2.0 * _COMPONENT_MAX)
    return max(0, min(_COMPONENT_MASK, _java_round(normalized * _COMPONENT_MASK)))


def _dequantize(value: int) -> float:
    normalized = value / _COMPONENT_MASK
    return normalized * (2.0 * _COMPONENT_MAX) - _COMPONENT_MAX


class SmallestThreeQuaternion:
    """Compact rotation packing: 2-bit largest index plus three 10-bit components."""

    COMPONENT_BITS = COMPONENT_BITS

    @staticmethod
    def pack(x: float, y: float, z: float, w: float) -> int:
        """Pack a quaternion into a 32-bit smallest-three representation."""

        _validate_finite(x, y, z, w)
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm == 0.0:
            raise InvalidArgumentError("Quaternion must have non-zero norm.")
        components = [x / norm, y / norm, z / norm, w / norm]
        largest = 0
        for index in range(1, 4):
            if abs(components[index]) > abs(components[largest]):
                largest = index
        if components[largest] < 0.0:
            components = [-component for component in components]
        packed = largest & 3
        shift = 2
        for index in range(4):
            if index == largest:
                continue
            packed |= _quantize(components[index]) << shift
            shift += COMPONENT_BITS
        return _to_signed_32(packed)

    @staticmethod
    def unpack(packed: int) -> tuple[float, float, float, float]:
        """Unpack a smallest-three quaternion and reconstruct the omitted component."""

        largest = packed & 3
        components = [0.0, 0.0, 0.0, 0.0]
        sum_squares = 0.0
        shift = 2
        for index in range(4):
            if index == largest:
                continue
            quantized = (packed >> shift) & _COMPONENT_MASK
            value = _dequantize(quantized)
            components[index] = value
            sum_squares += value * value
            shift += COMPONENT_BITS
        components[largest] = math.sqrt(max(0.0, 1.0 - sum_squares))
        return (components[0], components[1], components[2], components[3])
