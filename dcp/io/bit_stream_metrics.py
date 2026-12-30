"""Live counters describing traffic through a bit stream implementation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BitStreamMetrics:
    """Mutable bit/byte counters exposed by stream implementations."""

    bits_read: int = 0
    bits_written: int = 0
    bytes_read: int = 0
    bytes_written: int = 0
    flushes: int = 0

    def record_bit_read(self) -> None:
        self.bits_read += 1

    def record_bits_read(self, count: int) -> None:
        self.bits_read += count

    def record_byte_read(self) -> None:
        self.bytes_read += 1
        self.bits_read += 8

    def record_bytes_read(self, count: int) -> None:
        self.bytes_read += count
        self.bits_read += count * 8

    def record_bit_write(self) -> None:
        self.bits_written += 1

    def record_bits_written(self, count: int) -> None:
        self.bits_written += count

    def record_byte_write(self) -> None:
        self.bytes_written += 1
        self.bits_written += 8

    def record_bytes_written(self, count: int) -> None:
        self.bytes_written += count
        self.bits_written += count * 8

    def record_flush(self) -> None:
        self.flushes += 1

    def reset(self) -> None:
        self.bits_read = 0
        self.bits_written = 0
        self.bytes_read = 0
        self.bytes_written = 0
        self.flushes = 0

    def __str__(self) -> str:
        return (
            f"bitsRead={self.bits_read} bitsWritten={self.bits_written} "
            f"bytesRead={self.bytes_read} bytesWritten={self.bytes_written} flushes={self.flushes}"
        )
