"""Streaming bit and byte output abstraction with metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Union

from dcp.io.bit_stream_metrics import BitStreamMetrics

BytesLike = Union[bytes, bytearray, memoryview]


class BitOutputStream(ABC):
    """Abstract sink for bits with byte helpers, flushing and metrics."""

    @abstractmethod
    def write_bit(self, bit: Any) -> None:
        """Write a single bit."""

    def write_byte(self, value: int) -> None:
        """Write the low eight bits of ``value``, MSB first."""

        value &= 0xFF
        for bit_index in range(7, -1, -1):
            self.write_bit((value >> bit_index) & 1)

    def write_bytes(self, data: BytesLike) -> None:
        """Write every byte of ``data`` in order."""

        for byte in data:
            self.write_byte(byte)

    def write_bits(self, bits: Iterable[Any]) -> None:
        """Write every bit in ``bits`` in order."""

        for bit in bits:
            self.write_bit(bit)

    @abstractmethod
    def flush_bits(self) -> None:
        """Flush any buffered bits; a partial byte is zero-padded."""

    @property
    def metrics(self) -> BitStreamMetrics:
        """Return live traffic counters for this stream."""

        return BitStreamMetrics()

    def close(self) -> None:
        """Flush buffered bits."""

        self.flush_bits()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
