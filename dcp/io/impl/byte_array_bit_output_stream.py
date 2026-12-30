"""In-memory growable bit output stream."""

from __future__ import annotations

from typing import Iterable, Union

from dcp.entities.bit import Bit
from dcp.io.bit_output_stream import BitOutputStream, BytesLike
from dcp.io.bit_stream_metrics import BitStreamMetrics

_FIRST_BIT = 0x80
_LAST_BIT = 0x01
_INITIAL_CAPACITY = 256


class ByteArrayBitOutputStream(BitOutputStream):
    """Write bits to an in-memory bytearray."""

    def __init__(self, capacity: int = _INITIAL_CAPACITY) -> None:
        self._buffer = bytearray(capacity)
        self._size = 0
        self._mask = _FIRST_BIT
        self._current = 0
        self._metrics = BitStreamMetrics()

    def _append_byte(self, value: int) -> None:
        if self._size == len(self._buffer):
            self._buffer.extend(bytes(len(self._buffer)))
        self._buffer[self._size] = value
        self._size += 1

    def write_bit(self, bit: Union[Bit, bool, int]) -> None:
        self._metrics.record_bit_write()
        if bool(bit):
            self._current |= self._mask
        if self._mask != _LAST_BIT:
            self._mask >>= 1
        else:
            self._append_byte(self._current)
            self._mask = _FIRST_BIT
            self._current = 0

    def write_byte(self, value: int) -> None:
        if self._mask == _FIRST_BIT:
            self._append_byte(value & 0xFF)
            self._metrics.record_byte_write()
            return
        value &= 0xFF
        for bit_index in range(7, -1, -1):
            self.write_bit((value >> bit_index) & 1)

    def write_bytes(self, data: BytesLike) -> None:
        if self._mask != _FIRST_BIT:
            super().write_bytes(data)
            return
        length = len(data)
        if length == 0:
            return
        required = self._size + length
        if required > len(self._buffer):
            new_length = max(len(self._buffer), 1)
            while new_length < required:
                new_length *= 2
            self._buffer.extend(bytes(new_length - len(self._buffer)))
        self._buffer[self._size : self._size + length] = bytes(data)
        self._size = required
        self._metrics.record_bytes_written(length)

    def write_bits(self, bits: Iterable[Union[Bit, bool, int]]) -> None:
        for bit in bits:
            self.write_bit(bit)

    def flush_bits(self) -> None:
        if self._mask != _FIRST_BIT:
            self._append_byte(self._current)
            self._mask = _FIRST_BIT
            self._current = 0
        self._metrics.record_flush()

    def to_bytes(self) -> bytes:
        """Flush any partial byte and return a copy of the written bytes."""

        if self._mask != _FIRST_BIT:
            self.flush_bits()
        return bytes(self._buffer[: self._size])

    getvalue = to_bytes

    def __bytes__(self) -> bytes:
        return self.to_bytes()

    def __len__(self) -> int:
        return self._size

    @property
    def metrics(self) -> BitStreamMetrics:
        return self._metrics
