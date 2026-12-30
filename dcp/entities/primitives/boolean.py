"""Bit-stream serializable boolean primitive."""

from __future__ import annotations

import builtins

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class Boolean(BitStreamSerializable):
    """A single boolean value encoded as one bit."""

    __slots__ = ("_value",)

    def __init__(self, value: bool | Bit | int = False) -> None:
        if isinstance(value, Bit):
            self._value = bool(value)
        elif isinstance(value, bool):
            self._value = value
        elif isinstance(value, int) and value in (0, 1):
            self._value = bool(value)
        else:
            raise InvalidArgumentError(f"Expected bool or Bit. Value: {value!r}")

    @classmethod
    def from_bit(cls, bit_value: Bit) -> Boolean:
        return cls(bool(bit_value))

    @property
    def value(self) -> bool:
        return self._value

    def __bool__(self) -> bool:
        return self._value

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> Boolean:
        return cls(bit_input_stream.read_bit())

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        bit_output_stream.write_bit(Bit.TRUE if self._value else Bit.FALSE)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Boolean):
            return self._value == other._value
        if isinstance(other, Bit):
            return self._value == bool(other)
        if isinstance(other, bool):
            return self._value == other
        if isinstance(other, str):
            if other == "0":
                return self._value is False
            if other == "1":
                return self._value is True
            return False
        if isinstance(other, (int, float)):
            try:
                numeric = int(other)
            except (ValueError, OverflowError):
                return False
            if numeric == 0:
                return self._value is False
            if numeric == 1:
                return self._value is True
            return False
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return "true" if self._value else "false"

    def __repr__(self) -> str:
        return f"Boolean({self._value})"

    def bool(self) -> builtins.bool:
        return self._value


__all__ = ["Boolean"]
