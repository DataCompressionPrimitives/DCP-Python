"""Signed sign-magnitude integer primitive."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.entropy.entropy_util import EntropyUtil
from dcp.entities.primitives.boolean import Boolean
from dcp.entities.primitives.unsigned_integer import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import to_signed_64


class Integer(BitStreamSerializable):
    """A signed integer encoded as a sign bit followed by an unsigned magnitude."""

    __slots__ = ("_is_negative", "_size_in_bits", "_unsigned")

    def __init__(self, value: int = 0, size_in_bits: int | None = None) -> None:
        if size_in_bits is None:
            size_in_bits = value
            value = 0
        is_negative = value < 0
        unsigned_value = to_signed_64(-value) if is_negative else value
        size_in_bits_unsigned = size_in_bits - 1
        needed_size_in_bits = EntropyUtil.find_size_of_bits_to_hold(unsigned_value)
        if needed_size_in_bits > size_in_bits_unsigned:
            raise InvalidArgumentError(
                f"Size too small to Hold Value. NeededSize: {needed_size_in_bits} SizeUnsigned: {size_in_bits_unsigned}"
            )
        self._size_in_bits = size_in_bits
        self._is_negative = is_negative
        self._unsigned = UnsignedInteger(unsigned_value, size_in_bits_unsigned)

    @property
    def value(self) -> int:
        unsigned_value = self._unsigned.value
        return -unsigned_value if self._is_negative else unsigned_value

    @property
    def size_in_bits(self) -> int:
        return self._size_in_bits

    @property
    def is_negative(self) -> bool:
        return self._is_negative

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, size_in_bits: int) -> Integer:
        cls(0, size_in_bits)
        is_negative = Boolean.read_from(bit_input_stream).value
        read_integer = UnsignedInteger.read_from(bit_input_stream, size_in_bits - 1)
        unsigned_value = read_integer.value
        integral_value = -unsigned_value if is_negative else unsigned_value
        return cls(integral_value, read_integer.size_in_bits + 1)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        Boolean(self._is_negative).write_to(bit_output_stream)
        self._unsigned.write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Integer):
            return self.value == other.value
        if isinstance(other, bool):
            return False
        if isinstance(other, int):
            return self.value == other
        if isinstance(other, float):
            try:
                return self.value == int(other)
            except (ValueError, OverflowError):
                return False
        return False

    def __hash__(self) -> int:
        return hash(self.value)

    def __int__(self) -> int:
        return self.value

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return f"Integer({self.value}, {self._size_in_bits})"


__all__ = ["Integer"]
