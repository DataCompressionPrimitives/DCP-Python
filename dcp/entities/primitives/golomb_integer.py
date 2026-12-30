"""Golomb-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives.golomb_util import (
    checked_combine,
    read_truncated_binary,
    truncated_binary_size_in_bits,
    write_truncated_binary,
)
from dcp.entities.primitives.unary_integer import UnaryInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_LONG_MAX = (1 << 63) - 1


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _validate_parameter(parameter: int) -> None:
    if parameter < 1:
        raise InvalidArgumentError(f"Golomb parameter m must be >= 1. m: {parameter}")
    if parameter > _LONG_MAX:
        raise InvalidArgumentError(f"Golomb parameter m must fit in 64 bits. m: {parameter}")


class GolombInteger(BitStreamSerializable):
    """Golomb-coded non-negative integer with parameter ``m >= 1``."""

    __slots__ = ("_parameter", "_value")

    def __init__(self, value: int = 0, parameter: int = 1) -> None:
        _validate_value(value)
        _validate_parameter(parameter)
        self._value = value
        self._parameter = parameter

    @property
    def value(self) -> int:
        return self._value

    @property
    def parameter(self) -> int:
        return self._parameter

    @property
    def size_in_bits(self) -> int:
        return self.size_in_bits_for_value(self._value, self._parameter)

    @staticmethod
    def size_in_bits_for_value(value: int, parameter: int = 1) -> int:
        _validate_value(value)
        _validate_parameter(parameter)
        quotient = value // parameter
        if parameter == 1:
            if quotient == _LONG_MAX:
                raise InvalidArgumentError("Golomb size out of range.")
            return quotient + 1
        remainder = value % parameter
        total_bits = quotient + 1 + truncated_binary_size_in_bits(remainder, parameter)
        if total_bits > _LONG_MAX:
            raise InvalidArgumentError("Golomb size out of range.")
        return total_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, parameter: int = 1) -> GolombInteger:
        _validate_parameter(parameter)
        quotient = UnaryInteger.read_from(bit_input_stream).value
        if parameter == 1:
            return cls(quotient, parameter)
        remainder = read_truncated_binary(bit_input_stream, parameter)
        return cls(checked_combine(quotient, parameter, remainder), parameter)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        quotient = self._value // self._parameter
        UnaryInteger(quotient).write_to(bit_output_stream)
        if self._parameter == 1:
            return
        remainder = self._value % self._parameter
        write_truncated_binary(bit_output_stream, remainder, self._parameter)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, GolombInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"GolombInteger({self._value}, {self._parameter})"


__all__ = ["GolombInteger"]
