"""Wire-format helpers matching DCP's bit-stream primitives used by lossy codecs."""

from __future__ import annotations

import struct
from typing import Sequence

from dcp.entities.bit import Bit
from dcp.entities.constants import BITS_IN_AN_INT, MASK_64
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_SIGNED_INT_MAX_MAGNITUDE = (1 << (BITS_IN_AN_INT - 1)) - 1


def write_unsigned(output: BitOutputStream, value: int, size_in_bits: int) -> None:
    """Write an unsigned fixed-width integer, matching ``BitStreamCodecSupport``."""

    if size_in_bits < 0 or size_in_bits > 64:
        raise InvalidArgumentError(f"Size must be in range 0-64. Size: {size_in_bits}")
    if size_in_bits <= 63:
        if value < 0:
            raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
        maximum = (1 << size_in_bits) - 1
        if value > maximum:
            raise InvalidArgumentError(f"Value cannot be greater than Maximum: {maximum}. Value: {value}")
        unsigned = value
    else:
        unsigned = value & MASK_64
    for bit_index in range(size_in_bits - 1, -1, -1):
        output.write_bit(Bit.TRUE if (unsigned >> bit_index) & 1 else Bit.FALSE)


def read_unsigned(input_stream: BitInputStream, size_in_bits: int) -> int:
    """Read an unsigned fixed-width integer, returning signed 64-bit for width 64."""

    if size_in_bits < 0 or size_in_bits > 64:
        raise InvalidArgumentError(f"Size must be in range 0-64. Size: {size_in_bits}")
    value = 0
    for _ in range(size_in_bits):
        value = (value << 1) | int(input_stream.read_bit())
    if size_in_bits == 64 and value >= (1 << 63):
        return value - (1 << 64)
    return value


def write_signed(output: BitOutputStream, value: int, size_in_bits: int) -> None:
    """Write a sign-magnitude signed integer, matching DCP's ``Integer`` primitive."""

    if size_in_bits < 1:
        raise InvalidArgumentError(f"Signed integer size must be at least 1. Size: {size_in_bits}")
    is_negative = value < 0
    magnitude = -value if is_negative else value
    unsigned_size = size_in_bits - 1
    maximum = (1 << unsigned_size) - 1
    if magnitude > maximum:
        raise InvalidArgumentError(
            f"Size too small to Hold Value. NeededSize: {magnitude.bit_length()} SizeUnsigned: {unsigned_size}"
        )
    output.write_bit(Bit.TRUE if is_negative else Bit.FALSE)
    write_unsigned(output, magnitude, unsigned_size)


def read_signed(input_stream: BitInputStream, size_in_bits: int) -> int:
    """Read a sign-magnitude signed integer."""

    if size_in_bits < 1:
        raise InvalidArgumentError(f"Signed integer size must be at least 1. Size: {size_in_bits}")
    is_negative = bool(input_stream.read_bit())
    magnitude = read_unsigned(input_stream, size_in_bits - 1)
    return -magnitude if is_negative else magnitude


def write_int(output: BitOutputStream, value: int) -> None:
    """Write a 32-bit sign-magnitude signed integer."""

    if value > _SIGNED_INT_MAX_MAGNITUDE or value < -_SIGNED_INT_MAX_MAGNITUDE:
        raise InvalidArgumentError(f"Value does not fit in a 32-bit DCP signed integer: {value}")
    write_signed(output, value, BITS_IN_AN_INT)


def read_int(input_stream: BitInputStream) -> int:
    """Read a 32-bit sign-magnitude signed integer."""

    return read_signed(input_stream, BITS_IN_AN_INT)


def write_double(output: BitOutputStream, value: float) -> None:
    """Write an IEEE-754 double as sign, exponent and mantissa bits."""

    output.write_bytes(struct.pack(">d", value))


def read_double(input_stream: BitInputStream) -> float:
    """Read an IEEE-754 double encoded as sign, exponent and mantissa bits."""

    return float(struct.unpack(">d", input_stream.read_bytes(8))[0])


def write_doubles(output: BitOutputStream, values: Sequence[float]) -> None:
    """Write a length-prefixed sequence of doubles."""

    if values is None:
        raise InvalidArgumentError("Values must not be null.")
    write_int(output, len(values))
    for value in values:
        write_double(output, value)


def read_doubles(input_stream: BitInputStream) -> list[float]:
    """Read a length-prefixed sequence of doubles."""

    count = read_int(input_stream)
    if count < 0:
        raise InvalidArgumentError(f"Negative value count: {count}")
    return [read_double(input_stream) for _ in range(count)]
