"""Streaming transform from float quaternions to smallest-three packed values."""

from __future__ import annotations

from dcp.entities.graphics._transform_io import (
    checked_transform_count,
    read_big_endian_float,
    read_big_endian_int,
    write_big_endian_float,
    write_big_endian_int,
)
from dcp.entities.graphics.smallest_three_quaternion import SmallestThreeQuaternion
from dcp.entities.transform import BitStreamTransform
from dcp.io import BitInputStream, BitOutputStream


class SmallestThreeQuaternionTransform(BitStreamTransform[int | None]):
    """Encode 32-bit float quaternions to packed 32-bit quaternions and back."""

    def forward(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        count = checked_transform_count(hint, output, input)
        for _ in range(count):
            x = read_big_endian_float(input)
            y = read_big_endian_float(input)
            z = read_big_endian_float(input)
            w = read_big_endian_float(input)
            packed = SmallestThreeQuaternion.pack(x, y, z, w)
            write_big_endian_int(output, packed)

    def inverse(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        count = checked_transform_count(hint, output, input)
        for _ in range(count):
            packed = read_big_endian_int(input)
            quaternion = SmallestThreeQuaternion.unpack(packed)
            for component in quaternion:
                write_big_endian_float(output, component)
