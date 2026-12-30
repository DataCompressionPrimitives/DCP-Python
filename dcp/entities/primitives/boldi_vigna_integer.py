"""Boldi-Vigna (zeta) coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.entities.constants import MASK_64
from dcp.entities.primitives.elias_gamma_integer import EliasGammaInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, to_signed_64, to_unsigned_64, write_unsigned_long

_LONG_MAX = (1 << 63) - 1
_UNSIGNED_2_63 = 1 << 63


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _validate_parameter(parameter: int) -> None:
    if parameter < 1 or parameter > 15:
        raise InvalidArgumentError(f"Boldi-Vigna parameter k must be in range 1-15. k: {parameter}")


def _floor_log2_of_shifted(value: int) -> int:
    if value == _LONG_MAX:
        return 63
    return (value + 1).bit_length() - 1


class BoldiVignaInteger(BitStreamSerializable):
    """Boldi-Vigna zeta-coded non-negative integer with parameter ``1 <= k <= 15``."""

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
        if parameter == 1:
            return EliasGammaInteger.size_in_bits_for_value(value)
        floor_log2 = _floor_log2_of_shifted(value)
        h = floor_log2 // parameter
        hk = h * parameter
        bit_count = hk + parameter
        shifted_value = _UNSIGNED_2_63 if value == _LONG_MAX else value + 1
        threshold = 1 << hk
        remainder = shifted_value - threshold
        remainder_bits = bit_count - 1 if (remainder & MASK_64) < threshold else bit_count
        return h + 1 + remainder_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, parameter: int = 1) -> BoldiVignaInteger:
        _validate_parameter(parameter)
        if parameter == 1:
            decoded_value = EliasGammaInteger.read_from(bit_input_stream).value
            return cls(decoded_value, 1)
        h = 0
        while not bool(bit_input_stream.read_bit()):
            h += 1
            if h > 64:
                raise InvalidArgumentError("Boldi-Vigna value out of range.")
        hk = h * parameter
        if hk > 63:
            raise InvalidArgumentError("Boldi-Vigna value out of range.")
        threshold = 1 << hk
        bit_count = hk + parameter
        first_bits_raw = read_unsigned_long(bit_input_stream, bit_count - 1)
        first_bits = to_unsigned_64(first_bits_raw)
        if first_bits < threshold:
            remainder = first_bits
        else:
            extra_bit = int(bit_input_stream.read_bit())
            combined = ((first_bits << 1) | extra_bit) & MASK_64
            remainder = (combined - threshold) & MASK_64
        decoded_value = to_signed_64((threshold + remainder - 1) & MASK_64)
        return cls(decoded_value, parameter)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        if self._parameter == 1:
            EliasGammaInteger(self._value).write_to(bit_output_stream)
            return
        floor_log2 = _floor_log2_of_shifted(self._value)
        h = floor_log2 // self._parameter
        hk = h * self._parameter
        bit_count = hk + self._parameter
        shifted_value = _UNSIGNED_2_63 if self._value == _LONG_MAX else self._value + 1
        threshold = 1 << hk
        remainder = shifted_value - threshold
        for _ in range(h):
            bit_output_stream.write_bit(Bit.FALSE)
        bit_output_stream.write_bit(Bit.TRUE)
        if (remainder & MASK_64) < threshold:
            write_unsigned_long(bit_output_stream, remainder, bit_count - 1)
        else:
            write_unsigned_long(bit_output_stream, remainder + threshold, bit_count)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BoldiVignaInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"BoldiVignaInteger({self._value}, {self._parameter})"


__all__ = ["BoldiVignaInteger"]
