"""Private big-endian 32-bit I/O helpers for graphics stream transforms."""

from __future__ import annotations

import struct

from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


def write_big_endian_int(output: BitOutputStream, value: int) -> None:
    for shift in (24, 16, 8, 0):
        output.write_byte((value >> shift) & 0xFF)


def read_big_endian_int(input_stream: BitInputStream) -> int:
    value = 0
    for _ in range(4):
        value = (value << 8) | (input_stream.read_byte() & 0xFF)
    return value


def write_big_endian_float(output: BitOutputStream, value: float) -> None:
    raw = struct.unpack(">I", struct.pack(">f", value))[0]
    write_big_endian_int(output, raw)


def read_big_endian_float(input_stream: BitInputStream) -> float:
    raw = read_big_endian_int(input_stream)
    return float(struct.unpack(">f", raw.to_bytes(4, "big"))[0])


def checked_transform_count(
    hint: int | None,
    output: BitOutputStream | None,
    input_stream: BitInputStream | None,
) -> int:
    if output is None or input_stream is None:
        raise InvalidArgumentError("Output and input streams must not be null.")
    if hint is None or hint < 0:
        raise InvalidArgumentError("Transform count hint must be non-negative.")
    return hint
