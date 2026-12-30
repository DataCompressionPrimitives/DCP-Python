"""Streaming bit and byte input abstraction with metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Iterator, List

from dcp.io.bit_stream_metrics import BitStreamMetrics

if TYPE_CHECKING:
    from dcp.entities.bit import Bit


class BitInputStream(ABC):
    """Abstract source of bits with byte helpers and usage metrics."""

    @abstractmethod
    def read_bit(self) -> Bit:
        """Read and return the next bit."""

    def read_byte(self) -> int:
        """Read eight bits as an unsigned byte value (MSB first)."""

        value = 0
        for _ in range(8):
            value = (value << 1) | int(self.read_bit())
        return value

    def read_bytes(self, count: int) -> bytes:
        """Read ``count`` bytes and return them as a ``bytes`` object."""

        if count < 0:
            raise ValueError(f"Negative byte count: {count}")
        return bytes(self.read_byte() for _ in range(count))

    def read_bits(self, count: int) -> List[Bit]:
        """Read ``count`` bits and return them as a list."""

        if count < 0:
            raise ValueError(f"Negative bit count: {count}")
        return [self.read_bit() for _ in range(count)]

    def skip_bits(self, count: int) -> None:
        """Consume and discard ``count`` bits."""

        if count < 0:
            raise ValueError(f"Negative bit count: {count}")
        for _ in range(count):
            self.read_bit()

    @property
    def metrics(self) -> BitStreamMetrics:
        """Return live traffic counters for this stream."""

        return BitStreamMetrics()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def __iter__(self) -> Iterator[Bit]:
        while True:
            yield self.read_bit()
