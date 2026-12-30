"""Comma-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _validate_chunk_size(chunk_size_in_bits: int) -> None:
    if chunk_size_in_bits < 1 or chunk_size_in_bits > 63:
        raise InvalidArgumentError(f"Chunk size must be in range 1-63. ChunkSize: {chunk_size_in_bits}")


def _comma_value(chunk_size_in_bits: int) -> int:
    return (1 << chunk_size_in_bits) - 1


def _number_of_digits(value: int, base: int) -> int:
    digits = 0
    remaining = value
    while remaining > 0:
        remaining //= base
        digits += 1
    return digits


class CommaInteger(BitStreamSerializable):
    """Comma-coded non-negative integer using fixed-width chunks."""

    __slots__ = ("_chunk_size_in_bits", "_value")

    def __init__(self, value: int = 0, chunk_size_in_bits: int = 2) -> None:
        _validate_value(value)
        _validate_chunk_size(chunk_size_in_bits)
        self._value = value
        self._chunk_size_in_bits = chunk_size_in_bits

    @property
    def value(self) -> int:
        return self._value

    @property
    def chunk_size_in_bits(self) -> int:
        return self._chunk_size_in_bits

    @property
    def size_in_bits(self) -> int:
        return self.size_in_bits_for_value(self._value, self._chunk_size_in_bits)

    @staticmethod
    def size_in_bits_for_value(value: int, chunk_size_in_bits: int = 2) -> int:
        _validate_value(value)
        _validate_chunk_size(chunk_size_in_bits)
        if chunk_size_in_bits == 1:
            return value + 1
        base = _comma_value(chunk_size_in_bits)
        digits = _number_of_digits(value, base)
        return (digits + 1) * chunk_size_in_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, chunk_size_in_bits: int = 2) -> CommaInteger:
        _validate_chunk_size(chunk_size_in_bits)
        if chunk_size_in_bits == 1:
            count = 0
            while not bool(bit_input_stream.read_bit()):
                count += 1
                if count > _LONG_MAX:
                    raise InvalidArgumentError("Comma value out of range.")
            return cls(count, chunk_size_in_bits)
        comma = _comma_value(chunk_size_in_bits)
        base = comma
        value = 0
        while True:
            chunk = read_unsigned_long(bit_input_stream, chunk_size_in_bits)
            if chunk == comma:
                break
            if value > (_LONG_MAX - chunk) // base:
                raise InvalidArgumentError("Comma decoded value out of range.")
            value = value * base + chunk
        return cls(value, chunk_size_in_bits)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        if self._chunk_size_in_bits == 1:
            for _ in range(self._value):
                bit_output_stream.write_bit(Bit.FALSE)
            bit_output_stream.write_bit(Bit.TRUE)
            return
        comma = _comma_value(self._chunk_size_in_bits)
        base = comma
        if self._value == 0:
            write_unsigned_long(bit_output_stream, comma, self._chunk_size_in_bits)
            return
        remaining = self._value
        digits = [0] * _number_of_digits(self._value, base)
        for digit_index in range(len(digits)):
            digits[digit_index] = remaining % base
            remaining //= base
        for digit in reversed(digits):
            write_unsigned_long(bit_output_stream, digit, self._chunk_size_in_bits)
        write_unsigned_long(bit_output_stream, comma, self._chunk_size_in_bits)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CommaInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"CommaInteger({self._value}, {self._chunk_size_in_bits})"


__all__ = ["CommaInteger"]
