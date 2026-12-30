"""Unsigned fixed-width integer primitive backed by a Python int."""

from __future__ import annotations

from typing import Iterable, Iterator

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.entities.constants import BITS_IN_A_INTEGER
from dcp.entities.entropy.entropy_util import EntropyUtil
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class UnsignedInteger(BitStreamSerializable):
    """An unsigned integer encoded in a fixed number of bits (0-63)."""

    __slots__ = ("_size_in_bits", "_value")

    def __init__(self, value: int = 0, size_in_bits: int | None = None) -> None:
        if size_in_bits is None:
            size_in_bits = value
            value = 0
        if value < 0:
            raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
        maximum_value = EntropyUtil.find_maximum_value_representible(size_in_bits)
        if value > maximum_value:
            raise InvalidArgumentError(f"Value cannot be greater than Maximum: {maximum_value}. Value: {value}")
        self._value = value
        self._size_in_bits = size_in_bits

    @classmethod
    def from_bits(cls, bits: Iterable[Bit], size_in_bits: int) -> UnsignedInteger:
        max_size_in_bits = BITS_IN_A_INTEGER - 1
        if size_in_bits > max_size_in_bits:
            raise InvalidArgumentError(
                f"Given Size cannot be greater than Maximum: {max_size_in_bits}. Size: {size_in_bits}"
            )
        if size_in_bits < 0:
            raise InvalidArgumentError(f"Size cannot be negative. Size: {size_in_bits}")
        integral_value = 0
        mask = 1 << size_in_bits
        for bit in bits:
            mask >>= 1
            if bool(bit):
                integral_value |= mask
        return cls(integral_value, size_in_bits)

    @property
    def value(self) -> int:
        return self._value

    @property
    def size_in_bits(self) -> int:
        return self._size_in_bits

    def __iter__(self) -> Iterator[Bit]:
        mask = 1 << self._size_in_bits
        while mask != 1:
            mask >>= 1
            yield Bit.TRUE if self._value & mask else Bit.FALSE

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, size_in_bits: int) -> UnsignedInteger:
        EntropyUtil.find_maximum_value_representible(size_in_bits)
        bits = bit_input_stream.read_bits(size_in_bits)
        return cls.from_bits(bits, size_in_bits)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        bit_output_stream.write_bits(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, UnsignedInteger):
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

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"UnsignedInteger({self._value}, {self._size_in_bits})"


__all__ = ["UnsignedInteger"]
