"""Content-defined chunking using a polynomial rolling hash boundary condition."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.entities.specialized.rolling_hash import RollingHash
from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike


@dataclass(frozen=True)
class Chunk:
    """An immutable chunk offset and length within the original data."""

    offset: int
    length: int


def chunk(
    data: BytesLike | None,
    minimum_chunk_size: int,
    maximum_chunk_size: int,
    average_chunk_size: int,
    base: int,
) -> list[Chunk]:
    """Split ``data`` into content-defined chunks."""

    if data is None:
        raise InvalidArgumentError("Data must not be null.")
    if minimum_chunk_size < 1 or maximum_chunk_size < minimum_chunk_size:
        raise InvalidArgumentError("Invalid content-defined chunk bounds.")
    if average_chunk_size < 1 or (average_chunk_size & (average_chunk_size - 1)):
        raise InvalidArgumentError("Average chunk size must be a power of two.")
    raw = bytes(data)
    mask = average_chunk_size - 1
    window_size = min(32, minimum_chunk_size)
    chunks: list[Chunk] = []
    start = 0
    while start < len(raw):
        limit = min(len(raw), start + maximum_chunk_size)
        rolling = RollingHash(window_size, base)
        end = limit
        for position in range(start, limit):
            if position - start < window_size:
                rolling.append(raw[position])
            else:
                rolling.slide(raw[position - window_size], raw[position])
            length = position - start + 1
            if length >= minimum_chunk_size and ((rolling.value & mask) == 0 or length == maximum_chunk_size):
                end = position + 1
                break
        chunks.append(Chunk(start, end - start))
        start = end
    return chunks


__all__ = ["Chunk", "chunk"]
