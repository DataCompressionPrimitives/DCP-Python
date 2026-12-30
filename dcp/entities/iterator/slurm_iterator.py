"""Strided permutation iterator over ``range(size)``."""

from __future__ import annotations

import math
from collections.abc import Iterator

from dcp.errors import InvalidArgumentError


class SlurmIterator(Iterator[int]):
    """Visit indices in ``[0, size)`` by repeated modular stride addition."""

    def __init__(self, size: int, stride: int | None = None) -> None:
        if size < 0:
            raise InvalidArgumentError(f"Size cannot be negative. Size: {size}")
        resolved_stride = self._default_stride(size) if stride is None else stride
        if size > 0 and (resolved_stride < 1 or math.gcd(size, resolved_stride) != 1):
            raise InvalidArgumentError(
                f"Stride must be positive and coprime to size. Size: {size} Stride: {resolved_stride}"
            )
        self._size = size
        self._stride = resolved_stride
        self._count = 0
        self._current = 0

    @staticmethod
    def _default_stride(size: int) -> int:
        if size <= 1:
            return 1
        candidate = max(1, size // 2)
        while math.gcd(size, candidate) != 1:
            candidate += 1
        return candidate

    def __iter__(self) -> SlurmIterator:
        return self

    def __next__(self) -> int:
        if self._count >= self._size:
            raise StopIteration("Slurm iterator exhausted.")
        value = self._current
        self._current = (self._current + self._stride) % self._size
        self._count += 1
        return value


__all__ = ["SlurmIterator"]
