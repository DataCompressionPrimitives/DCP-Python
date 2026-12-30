"""Elias Delta-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives.elias_gamma_integer import EliasGammaInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _bit_length_of_shifted_value(value: int) -> int:
    if value == _LONG_MAX:
        return 64
    return (value + 1).bit_length()


class EliasDeltaInteger(BitStreamSerializable):
    """Elias Delta-coded non-negative integer."""

    __slots__ = ("_value",)

    def __init__(self, value: int = 0) -> None:
        _validate(value)
        self._value = value

    @property
    def value(self) -> int:
        return self._value

    @property
    def size_in_bits(self) -> int:
        return self.size_in_bits_for_value(self._value)

    @staticmethod
    def size_in_bits_for_value(value: int) -> int:
        _validate(value)
        bit_length = _bit_length_of_shifted_value(value)
        leading_zero_bits = bit_length - 1
        return EliasGammaInteger.size_in_bits_for_value(leading_zero_bits) + leading_zero_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> EliasDeltaInteger:
        leading_zero_bits = EliasGammaInteger.read_from(bit_input_stream).value
        if leading_zero_bits > 63:
            raise InvalidArgumentError("Elias Delta value out of range.")
        if leading_zero_bits == 63:
            remaining_bits = read_unsigned_long(bit_input_stream, 63)
            if remaining_bits != 0:
                raise InvalidArgumentError("Elias Delta value out of range.")
            return cls(_LONG_MAX)
        remaining_bits = read_unsigned_long(bit_input_stream, int(leading_zero_bits))
        decoded_value = ((1 << leading_zero_bits) | remaining_bits) - 1
        return cls(decoded_value)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        if self._value == _LONG_MAX:
            EliasGammaInteger(63).write_to(bit_output_stream)
            write_unsigned_long(bit_output_stream, 0, 63)
            return
        shifted_value = self._value + 1
        bit_length = shifted_value.bit_length()
        leading_zero_bits = bit_length - 1
        EliasGammaInteger(leading_zero_bits).write_to(bit_output_stream)
        write_unsigned_long(bit_output_stream, shifted_value, leading_zero_bits)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EliasDeltaInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"EliasDeltaInteger({self._value})"


__all__ = ["EliasDeltaInteger"]
