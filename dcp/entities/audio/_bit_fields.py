"""Checked fixed-width unsigned bit-field helpers for audio framing."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long


def write_unsigned_field(output: BitOutputStream, value: int, size_in_bits: int) -> None:
    maximum = (1 << size_in_bits) - 1
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > maximum:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {maximum}. Value: {value}")
    write_unsigned_long(output, value, size_in_bits)


def read_unsigned_field(input_stream: BitInputStream, size_in_bits: int) -> int:
    return read_unsigned_long(input_stream, size_in_bits)
