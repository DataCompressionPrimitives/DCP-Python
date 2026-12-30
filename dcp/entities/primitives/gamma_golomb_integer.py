"""Gamma-Golomb-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives.elias_gamma_integer import EliasGammaInteger
from dcp.entities.primitives.golomb_util import (
    checked_combine,
    read_truncated_binary,
    truncated_binary_size_in_bits,
    write_truncated_binary,
)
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
        raise InvalidArgumentError(f"Gamma-Golomb parameter m must be >= 1. m: {parameter}")
    if parameter > _LONG_MAX:
        raise InvalidArgumentError(f"Gamma-Golomb parameter m must fit in 64 bits. m: {parameter}")


class GammaGolombInteger(BitStreamSerializable):
    """Gamma-Golomb-coded non-negative integer with parameter ``m >= 1``."""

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
        total_bits = EliasGammaInteger.size_in_bits_for_value(quotient)
        if parameter > 1:
            total_bits += truncated_binary_size_in_bits(value % parameter, parameter)
        if total_bits > _LONG_MAX:
            raise InvalidArgumentError("Gamma-Golomb size out of range.")
        return total_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, parameter: int = 1) -> GammaGolombInteger:
        _validate_parameter(parameter)
        quotient = EliasGammaInteger.read_from(bit_input_stream).value
        if parameter == 1:
            return cls(quotient, parameter)
        remainder = read_truncated_binary(bit_input_stream, parameter)
        return cls(checked_combine(quotient, parameter, remainder), parameter)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        quotient = self._value // self._parameter
        EliasGammaInteger(quotient).write_to(bit_output_stream)
        if self._parameter == 1:
            return
        remainder = self._value % self._parameter
        write_truncated_binary(bit_output_stream, remainder, self._parameter)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, GammaGolombInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"GammaGolombInteger({self._value}, {self._parameter})"


__all__ = ["GammaGolombInteger"]
