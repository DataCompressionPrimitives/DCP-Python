"""Sparse non-negative-indexed serializable mapping."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from typing import Generic, TypeVar, overload

from dcp.entities.array.sparse_array_support import SparseArraySupport
from dcp.entities.bit import BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

T = TypeVar("T", bound=BitStreamSerializable)
U = TypeVar("U")
_MAXIMUM_INDEX_EXCLUSIVE = 1 << 31


class IndexedArray(BitStreamSerializable, MutableMapping[int, T], Generic[T]):
    """Sparse mapping from non-negative integer indices to serializable values."""

    def __init__(self, prototype: T) -> None:
        if prototype is None:
            raise InvalidArgumentError("Prototype must not be null.")
        self._prototype = prototype
        self._entries: dict[int, T] = {}

    @property
    def prototype(self) -> T:
        return self._prototype

    @property
    def entries(self) -> dict[int, T]:
        return {index: self._entries[index] for index in sorted(self._entries)}

    @property
    def size(self) -> int:
        return len(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[int]:
        return iter(sorted(self._entries))

    def __contains__(self, index: object) -> bool:
        return isinstance(index, int) and index in self._entries

    def put(self, index: int, value: T) -> None:
        if index < 0:
            raise InvalidArgumentError(f"Index cannot be negative: {index}")
        if index >= _MAXIMUM_INDEX_EXCLUSIVE:
            raise InvalidArgumentError(f"Index out of range: {index}")
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        self._entries[index] = value

    @overload
    def get(self, index: int, /) -> T | None: ...

    @overload
    def get(self, index: int, default: T, /) -> T: ...

    @overload
    def get(self, index: int, default: U, /) -> T | U: ...

    def get(self, index: int, default: T | U | None = None, /) -> T | U | None:
        return self._entries.get(index, default)

    def remove(self, index: int) -> T | None:
        return self._entries.pop(index, None)

    def contains_index(self, index: int) -> bool:
        return index in self._entries

    def __getitem__(self, index: int) -> T:
        if index not in self._entries:
            raise KeyError(index)
        return self._entries[index]

    def __setitem__(self, index: int, value: T) -> None:
        self.put(index, value)

    def __delitem__(self, index: int) -> None:
        if index not in self._entries:
            raise KeyError(index)
        del self._entries[index]

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, prototype: T) -> IndexedArray[T]:
        decoded = cls(prototype)
        decoded._entries = SparseArraySupport.read_entries(
            bit_input_stream,
            prototype,
            _MAXIMUM_INDEX_EXCLUSIVE,
        )
        return decoded

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        SparseArraySupport.write_entries(bit_output_stream, self._entries)

    def __repr__(self) -> str:
        return f"IndexedArray({self._prototype!r}, {self.entries!r})"


__all__ = ["IndexedArray"]
