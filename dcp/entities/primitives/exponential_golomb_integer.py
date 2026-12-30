"""Exponential-Golomb-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives.elias_gamma_integer import EliasGammaInteger
from dcp.entities.primitives.golomb_util import write_gamma_with_raw_remainder
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _validate_parameter(parameter: int) -> None:
    if parameter < 0 or parameter > 63:
        raise InvalidArgumentError(f"Exponential-Golomb order k must be in range 0-63. k: {parameter}")


class ExponentialGolombInteger(BitStreamSerializable):
    """Exponential-Golomb-coded non-negative integer with order ``k >= 0``."""

    __slots__ = ("_parameter", "_value")

    def __init__(self, value: int = 0, parameter: int = 0) -> None:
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
    def size_in_bits_for_value(value: int, parameter: int = 0) -> int:
        _validate_value(value)
        _validate_parameter(parameter)
        quotient = 0 if parameter == 63 else value >> parameter
        total_bits = EliasGammaInteger.size_in_bits_for_value(quotient) + parameter
        if total_bits > _LONG_MAX:
            raise InvalidArgumentError("Exponential-Golomb size out of range.")
        return total_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, parameter: int = 0) -> ExponentialGolombInteger:
        _validate_parameter(parameter)
        quotient = EliasGammaInteger.read_from(bit_input_stream).value
        if parameter == 0:
            return cls(quotient, parameter)
        remainder = read_unsigned_long(bit_input_stream, parameter)
        if parameter == 63:
            if quotient != 0:
                raise InvalidArgumentError("Exponential-Golomb decoded value out of range.")
            return cls(remainder, parameter)
        if quotient > (_LONG_MAX >> parameter):
            raise InvalidArgumentError("Exponential-Golomb decoded value out of range.")
        return cls((quotient << parameter) | remainder, parameter)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        write_gamma_with_raw_remainder(bit_output_stream, self._value, self._parameter)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ExponentialGolombInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"ExponentialGolombInteger({self._value}, {self._parameter})"


__all__ = ["ExponentialGolombInteger"]
