"""Octahedral unit-normal mapping with configurable quantization."""

from __future__ import annotations

import math

from dcp.errors import InvalidArgumentError


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


class OctahedralNormal:
    """Octahedral encoding of unit normals into ``2 * bits`` bits."""

    MINIMUM_BITS = 2
    MAXIMUM_BITS = 15
    DEFAULT_BITS = 10

    @staticmethod
    def _validate_bits(bits: int) -> None:
        if bits < OctahedralNormal.MINIMUM_BITS or bits > OctahedralNormal.MAXIMUM_BITS:
            raise InvalidArgumentError(
                f"Octahedral bits must be in range {OctahedralNormal.MINIMUM_BITS}-"
                f"{OctahedralNormal.MAXIMUM_BITS}: {bits}"
            )

    @staticmethod
    def _sign(value: float) -> float:
        return 1.0 if value >= 0.0 else -1.0

    @staticmethod
    def _pack_coordinates(oct_x: float, oct_y: float, bits: int) -> int:
        mask = (1 << bits) - 1
        qx = max(0, min(mask, _java_round((oct_x + 1.0) * 0.5 * mask)))
        qy = max(0, min(mask, _java_round((oct_y + 1.0) * 0.5 * mask)))
        return qx | (qy << bits)

    @staticmethod
    def pack(x: float, y: float, z: float, bits: int = DEFAULT_BITS) -> int:
        """Map a 3D vector onto the octahedron and quantize it."""

        OctahedralNormal._validate_bits(bits)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise InvalidArgumentError("Normal components must be finite.")
        length = abs(x) + abs(y) + abs(z)
        if length == 0.0:
            return OctahedralNormal._pack_coordinates(0.0, 0.0, bits)
        oct_x = x / length
        oct_y = y / length
        if z < 0.0:
            old_x = oct_x
            oct_x = (1.0 - abs(oct_y)) * OctahedralNormal._sign(old_x)
            oct_y = (1.0 - abs(old_x)) * OctahedralNormal._sign(oct_y)
        return OctahedralNormal._pack_coordinates(oct_x, oct_y, bits)

    @staticmethod
    def unpack(packed: int, bits: int = DEFAULT_BITS) -> tuple[float, float, float]:
        """Unpack an octahedral normal and return a normalized 3D vector."""

        OctahedralNormal._validate_bits(bits)
        mask = (1 << bits) - 1
        qx = packed & mask
        qy = (packed >> bits) & mask
        x = (qx / mask) * 2.0 - 1.0
        y = (qy / mask) * 2.0 - 1.0
        z = 1.0 - abs(x) - abs(y)
        if z < 0.0:
            old_x = x
            x = (1.0 - abs(y)) * OctahedralNormal._sign(old_x)
            y = (1.0 - abs(old_x)) * OctahedralNormal._sign(y)
        length = math.sqrt(x * x + y * y + z * z)
        if length == 0.0:
            return (0.0, 0.0, 1.0)
        return (x / length, y / length, z / length)
