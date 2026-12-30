"""Unary-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class UnaryInteger(BitStreamSerializable):
    """Unary-coded non-negative integer: ``n`` one-bits then a terminating zero."""

    __slots__ = ("_value",)

    MAXIMUM_REASONABLE_VALUE = 1 << 20

    def __init__(self, value: int = 0) -> None:
        if value < 0:
            raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
        if value > self.MAXIMUM_REASONABLE_VALUE:
            raise InvalidArgumentError(
                f"Unary value exceeds reasonable limit {self.MAXIMUM_REASONABLE_VALUE}. Value: {value}"
            )
        self._value = value

    @property
    def value(self) -> int:
        return self._value

    @property
    def size_in_bits(self) -> int:
        return self._value + 1

    @staticmethod
    def size_in_bits_for_value(value: int) -> int:
        if value < 0:
            raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
        if value > UnaryInteger.MAXIMUM_REASONABLE_VALUE:
            raise InvalidArgumentError(
                f"Unary value exceeds reasonable limit {UnaryInteger.MAXIMUM_REASONABLE_VALUE}. Value: {value}"
            )
        return value + 1

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> UnaryInteger:
        count = 0
        while bool(bit_input_stream.read_bit()):
            count += 1
            if count > cls.MAXIMUM_REASONABLE_VALUE:
                raise InvalidArgumentError(f"Unary value exceeds reasonable limit {cls.MAXIMUM_REASONABLE_VALUE}.")
        return cls(count)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        for _ in range(self._value):
            bit_output_stream.write_bit(Bit.TRUE)
        bit_output_stream.write_bit(Bit.FALSE)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, UnaryInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"UnaryInteger({self._value})"


__all__ = ["UnaryInteger"]
