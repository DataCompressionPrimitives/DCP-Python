"""Internal helpers shared by the Golomb-family integer primitives."""

from __future__ import annotations

from dcp.entities.primitives.elias_gamma_integer import EliasGammaInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def ceil_log2(divisor: int) -> int:
    if divisor < 1:
        raise InvalidArgumentError(f"Divisor must be >= 1. Divisor: {divisor}")
    if divisor == 1:
        return 0
    return (divisor - 1).bit_length()


def threshold(bit_count: int, divisor: int) -> int:
    if bit_count <= 0:
        return 0
    if bit_count == 63:
        return (1 << 63) - divisor
    return (1 << bit_count) - divisor


def write_truncated_binary(bit_output_stream: BitOutputStream, remainder: int, divisor: int) -> None:
    bit_count = ceil_log2(divisor)
    if bit_count == 0:
        return
    cutoff = threshold(bit_count, divisor)
    if remainder < cutoff:
        write_unsigned_long(bit_output_stream, remainder, bit_count - 1)
    else:
        write_unsigned_long(bit_output_stream, remainder + cutoff, bit_count)


def read_truncated_binary(bit_input_stream: BitInputStream, divisor: int) -> int:
    bit_count = ceil_log2(divisor)
    if bit_count == 0:
        return 0
    cutoff = threshold(bit_count, divisor)
    if cutoff == 0:
        return read_unsigned_long(bit_input_stream, bit_count)
    first_bits = read_unsigned_long(bit_input_stream, bit_count - 1)
    if first_bits < cutoff:
        return first_bits
    extra_bit = int(bit_input_stream.read_bit())
    return ((first_bits << 1) | extra_bit) - cutoff


def truncated_binary_size_in_bits(remainder: int, divisor: int) -> int:
    bit_count = ceil_log2(divisor)
    if bit_count == 0:
        return 0
    cutoff = threshold(bit_count, divisor)
    return bit_count - 1 if remainder < cutoff else bit_count


def write_gamma_with_raw_remainder(bit_output_stream: BitOutputStream, value: int, parameter: int) -> None:
    quotient = 0 if parameter == 63 else value >> parameter
    EliasGammaInteger(quotient).write_to(bit_output_stream)
    if parameter > 0:
        write_unsigned_long(bit_output_stream, value, parameter)


def checked_combine(quotient: int, divisor: int, remainder: int) -> int:
    if quotient < 0 or divisor <= 0 or remainder < 0:
        raise InvalidArgumentError("Decoded value out of range.")
    if quotient > _LONG_MAX // divisor:
        raise InvalidArgumentError("Decoded value out of range.")
    product = quotient * divisor
    if remainder > _LONG_MAX - product:
        raise InvalidArgumentError("Decoded value out of range.")
    return product + remainder


__all__ = [
    "ceil_log2",
    "checked_combine",
    "read_truncated_binary",
    "threshold",
    "truncated_binary_size_in_bits",
    "write_gamma_with_raw_remainder",
    "write_truncated_binary",
]
