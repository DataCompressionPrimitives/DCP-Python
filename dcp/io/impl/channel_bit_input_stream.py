"""Buffered binary-stream-backed bit input with aligned byte fast paths."""

from __future__ import annotations

from typing import BinaryIO

from dcp.entities.bit import Bit
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.bit_input_stream import BitInputStream
from dcp.io.bit_stream_metrics import BitStreamMetrics

_FIRST_BIT = 0x80
_LAST_BIT = 0x01
_READ_BUFFER_SIZE = 8192


class ChannelBitInputStream(BitInputStream):
    """Read bits from a buffered binary stream (``io.BufferedReader``, ``BytesIO``...)."""

    def __init__(self, byte_channel: BinaryIO, buffer_size: int = _READ_BUFFER_SIZE) -> None:
        self._channel = byte_channel
        self._buffer_size = buffer_size
        self._buffer = b""
        self._buffer_position = 0
        self._mask = _FIRST_BIT
        self._current = 0
        self._metrics = BitStreamMetrics()

    def _read_channel_byte(self) -> int:
        if self._buffer_position >= len(self._buffer):
            data = self._channel.read(self._buffer_size)
            if not data:
                raise InvalidStateError("Unable to read from ReadableByteChannel.")
            self._buffer = bytes(data)
            self._buffer_position = 0
        value = self._buffer[self._buffer_position]
        self._buffer_position += 1
        return value

    def read_bit(self) -> Bit:
        self._metrics.record_bit_read()
        if self._mask == _FIRST_BIT:
            self._current = self._read_channel_byte()
        read_bit = Bit.TRUE if self._current & self._mask else Bit.FALSE
        if self._mask != _LAST_BIT:
            self._mask >>= 1
        else:
            self._mask = _FIRST_BIT
        return read_bit

    def read_byte(self) -> int:
        if self._mask == _FIRST_BIT:
            value = self._read_channel_byte()
            self._metrics.record_byte_read()
            return value
        value = 0
        for _ in range(8):
            value = (value << 1) | int(self.read_bit())
        return value

    def read_bytes(self, count: int) -> bytes:
        if count < 0:
            raise InvalidArgumentError(f"Negative byte count: {count}")
        if self._mask != _FIRST_BIT:
            return bytes(self.read_byte() for _ in range(count))
        chunks: list[bytes] = []
        remaining = count
        while remaining > 0:
            if self._buffer_position >= len(self._buffer):
                data = self._channel.read(self._buffer_size)
                if not data:
                    raise InvalidStateError("Unable to read from ReadableByteChannel.")
                self._buffer = bytes(data)
                self._buffer_position = 0
            chunk_length = min(remaining, len(self._buffer) - self._buffer_position)
            chunks.append(self._buffer[self._buffer_position : self._buffer_position + chunk_length])
            self._buffer_position += chunk_length
            self._metrics.record_bytes_read(chunk_length)
            remaining -= chunk_length
        return b"".join(chunks)

    @property
    def metrics(self) -> BitStreamMetrics:
        return self._metrics
