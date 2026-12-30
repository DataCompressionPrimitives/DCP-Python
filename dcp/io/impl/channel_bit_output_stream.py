"""Buffered binary-stream-backed bit output with aligned byte fast paths."""

from __future__ import annotations

from typing import BinaryIO, Iterable, Union

from dcp.entities.bit import Bit
from dcp.io.bit_output_stream import BitOutputStream, BytesLike
from dcp.io.bit_stream_metrics import BitStreamMetrics

_FIRST_BIT = 0x80
_LAST_BIT = 0x01
_WRITE_BUFFER_SIZE = 8192


class ChannelBitOutputStream(BitOutputStream):
    """Write bits to a buffered binary stream (``io.BufferedWriter``, ``BytesIO``...)."""

    def __init__(self, byte_channel: BinaryIO, buffer_size: int = _WRITE_BUFFER_SIZE) -> None:
        self._channel = byte_channel
        self._buffer_size = buffer_size
        self._buffer = bytearray()
        self._mask = _FIRST_BIT
        self._current = 0
        self._metrics = BitStreamMetrics()

    def _flush_buffer(self) -> None:
        if self._buffer:
            self._channel.write(bytes(self._buffer))
            self._buffer.clear()

    def _write_channel_byte(self, value: int) -> None:
        if len(self._buffer) >= self._buffer_size:
            self._flush_buffer()
        self._buffer.append(value)

    def write_bit(self, bit: Union[Bit, bool, int]) -> None:
        self._metrics.record_bit_write()
        if bool(bit):
            self._current |= self._mask
        if self._mask != _LAST_BIT:
            self._mask >>= 1
        else:
            self._write_channel_byte(self._current)
            self._mask = _FIRST_BIT
            self._current = 0

    def write_byte(self, value: int) -> None:
        if self._mask == _FIRST_BIT:
            self._write_channel_byte(value & 0xFF)
            self._metrics.record_byte_write()
            return
        value &= 0xFF
        for bit_index in range(7, -1, -1):
            self.write_bit((value >> bit_index) & 1)

    def write_bytes(self, data: BytesLike) -> None:
        if self._mask != _FIRST_BIT:
            super().write_bytes(data)
            return
        offset = 0
        remaining = len(data)
        raw = bytes(data)
        while remaining > 0:
            available = self._buffer_size - len(self._buffer)
            if available <= 0:
                self._flush_buffer()
                available = self._buffer_size
            chunk_length = min(remaining, available)
            self._buffer.extend(raw[offset : offset + chunk_length])
            self._metrics.record_bytes_written(chunk_length)
            offset += chunk_length
            remaining -= chunk_length

    def write_bits(self, bits: Iterable[Union[Bit, bool, int]]) -> None:
        for bit in bits:
            self.write_bit(bit)

    def flush_bits(self) -> None:
        if self._mask != _FIRST_BIT:
            self._write_channel_byte(self._current)
            self._mask = _FIRST_BIT
            self._current = 0
        self._flush_buffer()
        self._metrics.record_flush()

    @property
    def metrics(self) -> BitStreamMetrics:
        return self._metrics
