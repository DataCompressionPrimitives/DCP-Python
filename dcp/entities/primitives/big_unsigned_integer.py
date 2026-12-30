"""Arbitrary precision unsigned integer with a fixed bit width."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class BigUnsignedInteger(BitStreamSerializable):
    """An unsigned integer of arbitrary width backed by a Python ``int``."""

    __slots__ = ("_size_in_bits", "_value")

    def __init__(self, value: int | None = 0, size_in_bits: int | None = None) -> None:
        if size_in_bits is None:
            if value is None:
                raise InvalidArgumentError("Value must not be null.")
            size_in_bits = value
            value = 0
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        if value < 0:
            raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
        if size_in_bits < 0:
            raise InvalidArgumentError(f"Size cannot be negative. Size: {size_in_bits}")
        if value.bit_length() > size_in_bits:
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
    def read_from(cls, bit_input_stream: BitInputStream, size_in_bits: int) -> BigUnsignedInteger:
        cls(size_in_bits)
        decoded_value = 0
        for _ in range(size_in_bits):
            decoded_value <<= 1
            if bit_input_stream.read_bit():
                decoded_value |= 1
        return cls(decoded_value, size_in_bits)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        for bit_iter in range(self._size_in_bits - 1, -1, -1):
            bit_output_stream.write_bit(Bit.TRUE if (self._value >> bit_iter) & 1 else Bit.FALSE)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BigUnsignedInteger):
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
        return f"BigUnsignedInteger({self._value}, {self._size_in_bits})"


__all__ = ["BigUnsignedInteger"]
