"""In-memory bit input stream backed by a byte buffer."""

from __future__ import annotations

from typing import Optional, Union

from dcp.entities.bit import Bit
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io.bit_input_stream import BitInputStream
from dcp.io.bit_stream_metrics import BitStreamMetrics

Buffer = Union[bytes, bytearray, memoryview]
_FIRST_BIT = 0x80
_LAST_BIT = 0x01


class ByteArrayBitInputStream(BitInputStream):
    """Read bits from an in-memory byte buffer with aligned byte fast paths."""

    def __init__(self, data: Buffer, offset: int = 0, length: Optional[int] = None) -> None:
        if isinstance(data, memoryview) and data.ndim == 1 and data.format == "B":
            buffer = data
        else:
            buffer = memoryview(data).cast("B")
        if length is None:
            length = len(buffer) - offset
        if offset < 0 or length < 0 or offset + length > len(buffer):
            raise IndexOutOfBoundsError("Invalid data range.")
        self._data = buffer
        self._position = offset
        self._end = offset + length
        self._mask = _FIRST_BIT
        self._current = 0
        self._metrics = BitStreamMetrics()

    def read_bit(self) -> Bit:
        self._metrics.record_bit_read()
        if self._mask == _FIRST_BIT:
            if self._position >= self._end:
                raise InvalidStateError("No more bytes to read.")
            self._current = self._data[self._position]
            self._position += 1
        result = Bit.TRUE if self._current & self._mask else Bit.FALSE
        if self._mask != _LAST_BIT:
            self._mask >>= 1
        else:
            self._mask = _FIRST_BIT
        return result

    def read_byte(self) -> int:
        if self._mask == _FIRST_BIT:
            if self._position >= self._end:
                raise InvalidStateError("No more bytes to read.")
            value = int(self._data[self._position])
            self._position += 1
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
        if self._position + count > self._end:
            raise InvalidStateError("No more bytes to read.")
        value = bytes(self._data[self._position : self._position + count])
        self._position += count
        self._metrics.record_bytes_read(count)
        return value

    @property
    def available(self) -> int:
        """Number of whole bytes not yet consumed."""

        return max(0, self._end - self._position)

    @property
    def metrics(self) -> BitStreamMetrics:
        return self._metrics
