"""Protobuf/Thrift-style base-128 varint primitive."""

from __future__ import annotations

from dcp.entities.bit import BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import to_signed_64, to_unsigned_64, zigzag_decode, zigzag_encode


class Base128Varint(BitStreamSerializable):
    """A signed or unsigned base-128 varint (7 data bits per byte, LSB first)."""

    __slots__ = ("_signed", "_value")

    def __init__(self, value: int, signed: bool = False) -> None:
        self._value = to_signed_64(value)
        self._signed = signed

    @staticmethod
    def write_unsigned(output: BitOutputStream, value: int) -> None:
        if output is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        remaining = to_unsigned_64(value)
        while (remaining & ~0x7F) != 0:
            output.write_byte((remaining & 0x7F) | 0x80)
            remaining >>= 7
        output.write_byte(remaining)

    @staticmethod
    def read_unsigned(input: BitInputStream) -> int:
        if input is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        result = 0
        shift = 0
        while shift <= 63:
            current = input.read_byte() & 0xFF
            if shift == 63:
                if (current & 0x7E) != 0:
                    raise InvalidArgumentError("Base-128 varint overflows 64 bits.")
                result |= (current & 1) << 63
            else:
                result |= (current & 0x7F) << shift
            if (current & 0x80) == 0:
                return to_signed_64(result)
            shift += 7
        raise InvalidArgumentError("Base-128 varint is too long.")

    @staticmethod
    def write_signed(output: BitOutputStream, value: int) -> None:
        Base128Varint.write_unsigned(output, zigzag_encode(to_signed_64(value)))

    @staticmethod
    def read_signed(input: BitInputStream) -> int:
        return zigzag_decode(Base128Varint.read_unsigned(input))

    @classmethod
    def of_unsigned(cls, value: int) -> Base128Varint:
        return cls(to_signed_64(value), False)

    @classmethod
    def of_signed(cls, value: int) -> Base128Varint:
        return cls(to_signed_64(value), True)

    @property
    def value(self) -> int:
        return self._value

    @property
    def is_signed(self) -> bool:
        return self._signed

    def read_from(self, input: BitInputStream) -> Base128Varint:
        value = Base128Varint.read_signed(input) if self._signed else Base128Varint.read_unsigned(input)
        return Base128Varint(value, self._signed)

    def write_to(self, output: BitOutputStream) -> None:
        if self._signed:
            Base128Varint.write_signed(output, self._value)
        else:
            Base128Varint.write_unsigned(output, self._value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Base128Varint):
            return self._value == other._value and self._signed == other._signed
        if isinstance(other, bool):
            return False
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash((self._value, self._signed))

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        factory = "of_signed" if self._signed else "of_unsigned"
        return f"Base128Varint.{factory}({self._value})"


__all__ = ["Base128Varint"]
