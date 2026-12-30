"""Round-robin chunked interleaving iterator over multiple sources."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar, cast

from dcp.errors import InvalidArgumentError

T = TypeVar("T")
_MISSING = object()


class _Lookahead(Iterator[T]):
    """Iterator with a one-item lookahead for ``has_next`` checks."""

    def __init__(self, source: Iterable[T]) -> None:
        self._iterator = iter(source)
        self._buffered: object = _MISSING
        self._exhausted = False

    def has_next(self) -> bool:
        if self._buffered is not _MISSING:
            return True
        if self._exhausted:
            return False
        try:
            self._buffered = next(self._iterator)
        except StopIteration:
            self._exhausted = True
            return False
        return True

    def __next__(self) -> T:
        if not self.has_next():
            raise StopIteration
        value = cast(T, self._buffered)
        self._buffered = _MISSING
        return value


def _is_source_collection(candidate: object) -> bool:
    if isinstance(candidate, (str, bytes, bytearray)):
        return False
    if not isinstance(candidate, (list, tuple)):
        return False
    return all(
        isinstance(element, Iterable) and not isinstance(element, (str, bytes, bytearray)) for element in candidate
    )


class InterleavingIterator(Iterator[T], Generic[T]):
    """Interleave iterables in round-robin chunks of ``chunk_size``."""

    def __init__(self, chunk_size: int, *sources: Iterable[T]) -> None:
        if chunk_size < 1:
            raise InvalidArgumentError(f"Chunk size must be >= 1. ChunkSize: {chunk_size}")
        source_list: list[Iterable[T]]
        if len(sources) == 1 and _is_source_collection(sources[0]):
            source_list = list(cast(Iterable[Iterable[T]], sources[0]))
        else:
            source_list = list(sources)
        for source in source_list:
            if source is None:
                raise InvalidArgumentError("Source must not be null.")
        self._chunk_size = chunk_size
        self._iterators = [_Lookahead(source) for source in source_list]
        self._current_source = -1
        self._remaining_in_chunk = 0

    def _advance_to_available(self) -> bool:
        if not self._iterators:
            return False
        if self._remaining_in_chunk > 0 and self._iterators[self._current_source].has_next():
            return True
        for _ in range(len(self._iterators)):
            self._current_source = (self._current_source + 1) % len(self._iterators)
            if self._iterators[self._current_source].has_next():
                self._remaining_in_chunk = self._chunk_size
                return True
        return False

    def __iter__(self) -> InterleavingIterator[T]:
        return self

    def __next__(self) -> T:
        if not self._advance_to_available():
            raise StopIteration("Interleaving iterator exhausted.")
        self._remaining_in_chunk -= 1
        return next(self._iterators[self._current_source])


__all__ = ["InterleavingIterator"]
