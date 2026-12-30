"""Bit output stream recording written bits as a string."""

from __future__ import annotations

from typing import Union

from dcp.entities.bit import Bit
from dcp.entities.constants import BITS_IN_A_BYTE
from dcp.io.bit_output_stream import BitOutputStream


class MockBitOutputStream(BitOutputStream):
    """Record written bits as ``0``/``1`` characters."""

    def __init__(self, size: int = 4096) -> None:
        self._bits: list[str] = []
        self._capacity = size

    def write_bit(self, bit: Union[Bit, bool, int]) -> None:
        self._bits.append("1" if bool(bit) else "0")

    def flush_bits(self) -> None:
        remaining = len(self._bits) % BITS_IN_A_BYTE
        if remaining == 0:
            return
        self._bits.extend("0" * (BITS_IN_A_BYTE - remaining))

    def bit_string(self) -> str:
        return "".join(self._bits)

    def __str__(self) -> str:
        return self.bit_string()
