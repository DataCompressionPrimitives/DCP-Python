"""Bit input stream backed by an in-memory test bit string."""

from __future__ import annotations

from dcp.entities.bit import Bit
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.bit_input_stream import BitInputStream


class MockBitInputStream(BitInputStream):
    """Read bits from a string of ``0`` and ``1`` characters."""

    def __init__(self, bit_string: str) -> None:
        if bit_string is None:
            raise InvalidArgumentError("Given BitString is NULL.")
        self.bit_string = bit_string
        self._bit_iter = 0

    def read_bit(self) -> Bit:
        if self._bit_iter >= len(self.bit_string):
            raise InvalidStateError("No more bits to read.")
        value = Bit.from_char(self.bit_string[self._bit_iter])
        self._bit_iter += 1
        return value

    def __str__(self) -> str:
        return self.bit_string
