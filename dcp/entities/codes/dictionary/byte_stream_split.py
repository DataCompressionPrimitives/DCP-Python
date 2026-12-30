"""Byte Stream Split codec for IEEE-754 floats and doubles."""

from __future__ import annotations

import struct
from collections.abc import Sequence

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.constants import (
    BITS_IN_A_BYTE,
    BITS_IN_AN_INT,
    BYTES_IN_A_LONG,
    BYTES_IN_AN_INT,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_FLOAT_STRUCT = struct.Struct(">f")
_FLOAT_BITS_STRUCT = struct.Struct(">I")
_DOUBLE_STRUCT = struct.Struct(">d")
_DOUBLE_BITS_STRUCT = struct.Struct(">Q")
_MASK_32 = 0xFFFFFFFF


def _signed_int32(value: int) -> int:
    masked = value & _MASK_32
    return masked - (1 << 32) if masked >= (1 << 31) else masked


class ByteStreamSplit:
    """Split IEEE-754 values into independent byte lanes."""

    @staticmethod
    def write_floats(output: BitOutputStream | None, values: Sequence[float] | None) -> None:
        if output is None or values is None:
            raise InvalidArgumentError("Output and values must not be null.")
        BitStreamCodecSupport.write_unsigned(output, len(values), BITS_IN_AN_INT)
        bits_values = [_FLOAT_BITS_STRUCT.unpack(_FLOAT_STRUCT.pack(float(value)))[0] for value in values]
        for lane in range(BYTES_IN_AN_INT):
            shift = lane * BITS_IN_A_BYTE
            for bits in bits_values:
                output.write_byte((bits >> shift) & 0xFF)

    @staticmethod
    def read_floats(input: BitInputStream | None) -> list[float]:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        count = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        if count < 0:
            raise InvalidArgumentError("Invalid byte-stream-split count.")
        bits_values = [0] * count
        for lane in range(BYTES_IN_AN_INT):
            shift = lane * BITS_IN_A_BYTE
            for index in range(count):
                bits_values[index] |= (input.read_byte() & 0xFF) << shift
        return [float(_FLOAT_STRUCT.unpack(_FLOAT_BITS_STRUCT.pack(bits))[0]) for bits in bits_values]

    @staticmethod
    def write_doubles(output: BitOutputStream | None, values: Sequence[float] | None) -> None:
        if output is None or values is None:
            raise InvalidArgumentError("Output and values must not be null.")
        BitStreamCodecSupport.write_unsigned(output, len(values), BITS_IN_AN_INT)
        bits_values = [_DOUBLE_BITS_STRUCT.unpack(_DOUBLE_STRUCT.pack(float(value)))[0] for value in values]
        for lane in range(BYTES_IN_A_LONG):
            shift = lane * BITS_IN_A_BYTE
            for bits in bits_values:
                output.write_byte((bits >> shift) & 0xFF)

    @staticmethod
    def read_doubles(input: BitInputStream | None) -> list[float]:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        count = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        if count < 0:
            raise InvalidArgumentError("Invalid byte-stream-split count.")
        bits_values = [0] * count
        for lane in range(BYTES_IN_A_LONG):
            shift = lane * BITS_IN_A_BYTE
            for index in range(count):
                bits_values[index] |= (input.read_byte() & 0xFF) << shift
        return [float(_DOUBLE_STRUCT.unpack(_DOUBLE_BITS_STRUCT.pack(bits))[0]) for bits in bits_values]
