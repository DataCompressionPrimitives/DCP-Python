"""Elias Omega-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1
_UNSIGNED_2_63 = 1 << 63


def _validate(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _bit_length_of_unsigned(value: int) -> int:
    if value == 0:
        return 0
    return value.bit_length()


def _encode_groups(value: int) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    if value == _LONG_MAX:
        current_value = _UNSIGNED_2_63
        current_bit_length = 64
    else:
        current_value = value + 1
        current_bit_length = _bit_length_of_unsigned(current_value)
    while current_value != 1:
        groups.append((current_value, current_bit_length))
        next_value = current_bit_length - 1
        current_value = next_value
        current_bit_length = _bit_length_of_unsigned(current_value)
    return groups


class EliasOmegaInteger(BitStreamSerializable):
    """Elias Omega-coded non-negative integer."""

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
        if value == 0:
            return 1
        groups = _encode_groups(value)
        total_bits = 1
        for _, bit_length in groups:
            total_bits += bit_length
        return total_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> EliasOmegaInteger:
        state = 1
        while bool(bit_input_stream.read_bit()):
            if state < 1 or state > 63:
                raise InvalidArgumentError("Elias Omega value out of range.")
            bits_to_read = state
            next_bits = read_unsigned_long(bit_input_stream, bits_to_read)
            if bits_to_read == 63:
                if next_bits != 0:
                    raise InvalidArgumentError("Elias Omega value out of range.")
                state = _UNSIGNED_2_63
            else:
                state = (1 << bits_to_read) | next_bits
        return cls(state - 1)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        if self._value == 0:
            bit_output_stream.write_bit(Bit.FALSE)
            return
        groups = _encode_groups(self._value)
        for group_value, group_width in reversed(groups):
            write_unsigned_long(bit_output_stream, group_value, group_width)
        bit_output_stream.write_bit(Bit.FALSE)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EliasOmegaInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"EliasOmegaInteger({self._value})"


__all__ = ["EliasOmegaInteger"]
