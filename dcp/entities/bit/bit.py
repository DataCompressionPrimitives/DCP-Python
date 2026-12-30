"""A single bit value with boolean and integer helpers."""

from __future__ import annotations

from enum import IntEnum

from dcp.errors import InvalidArgumentError


class Bit(IntEnum):
    """A bit value: ``Bit.FALSE`` (0) or ``Bit.TRUE`` (1)."""

    FALSE = 0
    TRUE = 1

    @classmethod
    def from_bool(cls, value: bool) -> "Bit":
        return cls.TRUE if value else cls.FALSE

    @classmethod
    def from_str(cls, value: str) -> "Bit":
        if value == "0":
            return cls.FALSE
        if value == "1":
            return cls.TRUE
        raise InvalidArgumentError(f"Value should be 0 or 1. Value: {value}")

    @classmethod
    def from_char(cls, value: str) -> "Bit":
        return cls.from_str(value)

    @classmethod
    def from_int(cls, value: int) -> "Bit":
        if value == 0:
            return cls.FALSE
        if value == 1:
            return cls.TRUE
        raise InvalidArgumentError(f"Value should be 0 or 1. Value: {value}")

    def __bool__(self) -> bool:
        return self is Bit.TRUE

    def __str__(self) -> str:
        return "1" if self is Bit.TRUE else "0"

    def __repr__(self) -> str:
        return f"Bit.{self.name}"
