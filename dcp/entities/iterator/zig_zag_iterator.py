"""Iterator over signed integers in ZigZag order."""

from __future__ import annotations

from collections.abc import Iterator

from dcp.errors import InvalidArgumentError
from dcp.util import zigzag_decode

_LONG_MAX = (1 << 63) - 1


class ZigZagIterator(Iterator[int]):
    """Emit ``0, -1, 1, -2, 2, ...`` by decoding successive ZigZag codes."""

    def __init__(self, limit: int = _LONG_MAX) -> None:
        if limit < 0:
            raise InvalidArgumentError(f"Limit cannot be negative. Limit: {limit}")
        self._index = 0
        self._limit = limit

    def __iter__(self) -> ZigZagIterator:
        return self

    def __next__(self) -> int:
        if self._index >= self._limit:
            raise StopIteration("ZigZag iterator exhausted.")
        encoded = self._index
        self._index += 1
        return zigzag_decode(encoded)


__all__ = ["ZigZagIterator"]
