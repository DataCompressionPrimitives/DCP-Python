"""Levenstein-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _floor_log2(value: int) -> int:
    return value.bit_length() - 1


def _encode_levels(value: int) -> list[tuple[int, int]]:
    levels: list[tuple[int, int]] = []
    current_value = value
    while current_value > 1:
        width = _floor_log2(current_value)
        levels.append((current_value, width))
        current_value = width
    return levels


class LevensteinInteger(BitStreamSerializable):
    """Levenstein (Levenshtein)-coded non-negative integer."""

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
        levels = _encode_levels(value)
        total_bits = len(levels) + 2
        for _, width in levels:
            total_bits += width
        return total_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> LevensteinInteger:
        group_count = 0
        while bool(bit_input_stream.read_bit()):
            group_count += 1
            if group_count > 64:
                raise InvalidArgumentError("Levenstein value out of range.")
        if group_count == 0:
            return cls(0)
        state = 1
        for _ in range(1, group_count):
            if state > 62:
                raise InvalidArgumentError("Levenstein value out of range.")
            next_bits = read_unsigned_long(bit_input_stream, state)
            state = (1 << state) | next_bits
        return cls(state)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        if self._value == 0:
            bit_output_stream.write_bit(Bit.FALSE)
            return
        levels = _encode_levels(self._value)
        group_count = len(levels) + 1
        for _ in range(group_count):
            bit_output_stream.write_bit(Bit.TRUE)
        bit_output_stream.write_bit(Bit.FALSE)
        for level_value, level_width in reversed(levels):
            write_unsigned_long(bit_output_stream, level_value, level_width)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, LevensteinInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"LevensteinInteger({self._value})"


__all__ = ["LevensteinInteger"]
