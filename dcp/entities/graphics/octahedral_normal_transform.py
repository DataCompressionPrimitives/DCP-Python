"""Streaming transform from float unit normals to packed octahedral values."""

from __future__ import annotations

from dcp.entities.graphics._transform_io import (
    checked_transform_count,
    read_big_endian_float,
    read_big_endian_int,
    write_big_endian_float,
    write_big_endian_int,
)
from dcp.entities.graphics.octahedral_normal import OctahedralNormal
from dcp.entities.transform import BitStreamTransform
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class OctahedralNormalTransform(BitStreamTransform[int | None]):
    """Encode 32-bit float normals to packed octahedral integers and back."""

    def __init__(self, bits_per_component: int = OctahedralNormal.DEFAULT_BITS) -> None:
        if bits_per_component < OctahedralNormal.MINIMUM_BITS or bits_per_component > OctahedralNormal.MAXIMUM_BITS:
            raise InvalidArgumentError(
                f"Octahedral bits must be in range {OctahedralNormal.MINIMUM_BITS}-"
                f"{OctahedralNormal.MAXIMUM_BITS}: {bits_per_component}"
            )
        self._bits_per_component = bits_per_component

    @property
    def bits_per_component(self) -> int:
        return self._bits_per_component

    def forward(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        count = checked_transform_count(hint, output, input)
        for _ in range(count):
            x = read_big_endian_float(input)
            y = read_big_endian_float(input)
            z = read_big_endian_float(input)
            packed = OctahedralNormal.pack(x, y, z, self._bits_per_component)
            write_big_endian_int(output, packed)

    def inverse(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        count = checked_transform_count(hint, output, input)
        for _ in range(count):
            packed = read_big_endian_int(input)
            normal = OctahedralNormal.unpack(packed, self._bits_per_component)
            for component in normal:
                write_big_endian_float(output, component)
