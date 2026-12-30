"""3D Morton (Z-order) encoding, decoding and stable index sorting."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


class Morton3D:
    """Morton codes for non-negative 21-bit coordinates."""

    BITS_PER_COORDINATE = 21
    _MAXIMUM_COORDINATE = (1 << BITS_PER_COORDINATE) - 1

    @staticmethod
    def _validate_coordinate(coordinate: int) -> None:
        if coordinate < 0 or coordinate > Morton3D._MAXIMUM_COORDINATE:
            raise InvalidArgumentError(f"Morton coordinate out of range 0-{Morton3D._MAXIMUM_COORDINATE}: {coordinate}")

    @staticmethod
    def encode(x: int, y: int, z: int) -> int:
        """Encode a 3D coordinate as a 63-bit Morton code."""

        Morton3D._validate_coordinate(x)
        Morton3D._validate_coordinate(y)
        Morton3D._validate_coordinate(z)
        code = 0
        for bit in range(Morton3D.BITS_PER_COORDINATE):
            shift = bit * 3
            code |= ((x >> bit) & 1) << shift
            code |= ((y >> bit) & 1) << (shift + 1)
            code |= ((z >> bit) & 1) << (shift + 2)
        return code

    @staticmethod
    def decode(code: int) -> tuple[int, int, int]:
        """Decode a Morton code into its ``(x, y, z)`` coordinates."""

        if code < 0:
            raise InvalidArgumentError("Morton code must be non-negative.")
        x = y = z = 0
        for bit in range(Morton3D.BITS_PER_COORDINATE):
            shift = bit * 3
            x |= ((code >> shift) & 1) << bit
            y |= ((code >> (shift + 1)) & 1) << bit
            z |= ((code >> (shift + 2)) & 1) << bit
        return (x, y, z)

    @staticmethod
    def sort_order(x: Sequence[int], y: Sequence[int], z: Sequence[int]) -> list[int]:
        """Return indices sorted by Morton code, stable on equal codes."""

        if x is None or y is None or z is None:
            raise InvalidArgumentError("Coordinate arrays must not be null.")
        if len(x) != len(y) or len(x) != len(z):
            raise InvalidArgumentError("Coordinate arrays must have equal lengths.")
        keys = [Morton3D.encode(x[index], y[index], z[index]) for index in range(len(x))]
        return sorted(range(len(x)), key=keys.__getitem__)
