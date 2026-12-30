"""Arbitrary precision signed integer with a fixed bit width."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives.big_unsigned_integer import BigUnsignedInteger
from dcp.entities.primitives.boolean import Boolean
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class BigInteger(BitStreamSerializable):
    """A signed integer encoded as sign bit plus unsigned magnitude bits."""

    __slots__ = ("_size_in_bits", "_value")

    def __init__(self, value: int | None = 0, size_in_bits: int | None = None) -> None:
        if size_in_bits is None:
            if value is None:
                raise InvalidArgumentError("Value must not be null.")
            size_in_bits = value
            value = 0
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        if size_in_bits < 1:
            raise InvalidArgumentError(f"Size must be at least 1. Size: {size_in_bits}")
        magnitude = abs(value)
        if magnitude.bit_length() > size_in_bits - 1:
            raise InvalidArgumentError(f"Value does not fit in given size. Value: {value} Size: {size_in_bits}")
        self._value = value
        self._size_in_bits = size_in_bits

    @property
    def value(self) -> int:
        return self._value

    @property
    def size_in_bits(self) -> int:
        return self._size_in_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, size_in_bits: int) -> BigInteger:
        cls(size_in_bits)
        is_negative = Boolean.read_from(bit_input_stream).value
        magnitude = BigUnsignedInteger.read_from(bit_input_stream, size_in_bits - 1).value
        return cls(-magnitude if is_negative else magnitude, size_in_bits)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        is_negative = self._value < 0
        Boolean(is_negative).write_to(bit_output_stream)
        magnitude = abs(self._value)
        BigUnsignedInteger(magnitude, self._size_in_bits - 1).write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BigInteger):
            return self._value == other._value
        if isinstance(other, bool):
            return False
        if isinstance(other, int):
            return self._value == other
        if isinstance(other, float):
            try:
                return self._value == int(other)
            except (ValueError, OverflowError):
                return False
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __int__(self) -> int:
        return self._value

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"BigInteger({self._value}, {self._size_in_bits})"


__all__ = ["BigInteger"]
