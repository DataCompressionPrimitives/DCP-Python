"""Delta-of-delta timestamps and Gorilla-style XOR double coding."""

from __future__ import annotations

import struct
from collections.abc import Sequence

from dcp.entities.bit import Bit
from dcp.entities.constants import MASK_64
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import (
    read_unsigned_long,
    to_signed_64,
    to_unsigned_64,
    write_unsigned_long,
    zigzag_decode,
    zigzag_encode,
)

_INTEGER_MAX_VALUE = (1 << 31) - 1
_DOUBLE_STRUCT = struct.Struct(">d")
_UINT64_STRUCT = struct.Struct(">Q")


def delta_of_delta(values: Sequence[int] | None) -> list[int]:
    """Transform strictly ordered timestamps into delta-of-delta values."""

    if values is None:
        raise InvalidArgumentError("Values must not be null.")
    if len(values) == 0:
        return []
    result = [0] * len(values)
    result[0] = values[0]
    if len(values) == 1:
        return result
    result[1] = to_signed_64(values[1] - values[0])
    previous_delta = result[1]
    for index in range(2, len(values)):
        delta = to_signed_64(values[index] - values[index - 1])
        result[index] = to_signed_64(delta - previous_delta)
        previous_delta = delta
    return result


def inverse_delta_of_delta(delta_of_delta_values: Sequence[int] | None) -> list[int]:
    """Invert :func:`delta_of_delta` back into timestamps."""

    if delta_of_delta_values is None:
        raise InvalidArgumentError("Delta-of-delta values must not be null.")
    if len(delta_of_delta_values) == 0:
        return []
    values = [0] * len(delta_of_delta_values)
    values[0] = delta_of_delta_values[0]
    if len(delta_of_delta_values) == 1:
        return values
    delta = delta_of_delta_values[1]
    values[1] = to_signed_64(values[0] + delta)
    for index in range(2, len(delta_of_delta_values)):
        delta = to_signed_64(delta + delta_of_delta_values[index])
        values[index] = to_signed_64(values[index - 1] + delta)
    return values


def write_delta_of_delta(output: BitOutputStream, values: Sequence[int] | None) -> None:
    """Serialize delta-of-delta encoded timestamps to ``output``."""

    encoded = delta_of_delta(values)
    write_unsigned_long(output, len(encoded), 32)
    for value in encoded:
        write_unsigned_long(output, zigzag_encode(value), 64)


def read_delta_of_delta(input_stream: BitInputStream) -> list[int]:
    """Deserialize and restore timestamps written by :func:`write_delta_of_delta`."""

    count = read_unsigned_long(input_stream, 32)
    if count < 0 or count > _INTEGER_MAX_VALUE:
        raise InvalidArgumentError(f"Time-series count out of range: {count}")
    encoded = [0] * count
    for index in range(count):
        encoded[index] = zigzag_decode(read_unsigned_long(input_stream, 64))
    return inverse_delta_of_delta(encoded)


def write_xor_doubles(output: BitOutputStream, values: Sequence[float] | None) -> None:
    """Serialize doubles using Gorilla-style XOR with leading/trailing zero windows."""

    if values is None:
        raise InvalidArgumentError("Values must not be null.")
    write_unsigned_long(output, len(values), 32)
    if len(values) == 0:
        return
    previous = _double_to_bits(float(values[0]))
    write_unsigned_long(output, previous, 64)
    for index in range(1, len(values)):
        bits = _double_to_bits(float(values[index]))
        xor = bits ^ previous
        if xor == 0:
            output.write_bit(Bit.FALSE)
        else:
            output.write_bit(Bit.TRUE)
            leading = 64 - xor.bit_length()
            trailing = (xor & -xor).bit_length() - 1
            meaningful = 64 - leading - trailing
            write_unsigned_long(output, leading, 6)
            write_unsigned_long(output, meaningful - 1, 6)
            write_unsigned_long(output, xor >> trailing, meaningful)
        previous = bits


def read_xor_doubles(input_stream: BitInputStream) -> list[float]:
    """Deserialize doubles written by :func:`write_xor_doubles`."""

    count = read_unsigned_long(input_stream, 32)
    if count < 0 or count > _INTEGER_MAX_VALUE:
        raise InvalidArgumentError(f"Time-series count out of range: {count}")
    if count == 0:
        return []
    previous = to_unsigned_64(read_unsigned_long(input_stream, 64))
    values = [_bits_to_double(previous)]
    for _ in range(1, count):
        if not bool(input_stream.read_bit()):
            bits = previous
        else:
            leading = read_unsigned_long(input_stream, 6)
            meaningful = read_unsigned_long(input_stream, 6) + 1
            trailing = 64 - leading - meaningful
            if trailing < 0 or meaningful < 1 or meaningful > 64:
                raise InvalidArgumentError("Invalid XOR double window.")
            payload = to_unsigned_64(read_unsigned_long(input_stream, meaningful))
            xor = (payload << trailing) & MASK_64
            bits = previous ^ xor
        values.append(_bits_to_double(bits))
        previous = bits
    return values


def _bits_to_double(bits: int) -> float:
    return float(_DOUBLE_STRUCT.unpack(_UINT64_STRUCT.pack(bits & MASK_64))[0])


def _double_to_bits(value: float) -> int:
    return int(_UINT64_STRUCT.unpack(_DOUBLE_STRUCT.pack(value))[0])


__all__ = [
    "delta_of_delta",
    "inverse_delta_of_delta",
    "read_delta_of_delta",
    "read_xor_doubles",
    "write_delta_of_delta",
    "write_xor_doubles",
]
