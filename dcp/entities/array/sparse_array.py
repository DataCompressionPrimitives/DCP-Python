"""Fixed-length sparse array with a default value."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final, Generic, TypeVar, cast

from dcp.entities.array._support import read_like
from dcp.entities.array.sparse_array_support import SparseArraySupport
from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives import UnsignedInteger
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

T = TypeVar("T", bound=BitStreamSerializable)
_MAXIMUM_LENGTH = (1 << 31) - 1
_UNSET: Final[object] = object()


class SparseArray(BitStreamSerializable, Generic[T]):
    """Bounded sparse array storing only entries different from a default value."""

    def __init__(
        self,
        prototype: T,
        length: int = 0,
        default_value: T | object = _UNSET,
    ) -> None:
        if prototype is None:
            raise InvalidArgumentError("Prototype must not be null.")
        if default_value is _UNSET:
            resolved_default = prototype
        elif default_value is None:
            raise InvalidArgumentError("Default must not be null.")
        else:
            resolved_default = cast(T, default_value)
        if length < 0:
            raise InvalidArgumentError(f"Length cannot be negative: {length}")
        if length > _MAXIMUM_LENGTH:
            raise InvalidArgumentError(f"Length out of range: {length}")
        self._prototype = prototype
        self._length = length
        self._default_value = resolved_default
        self._entries: dict[int, T] = {}

    @property
    def prototype(self) -> T:
        return self._prototype

    @property
    def length(self) -> int:
        return self._length

    @property
    def default_value(self) -> T:
        return self._default_value

    @property
    def sparse_size(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> dict[int, T]:
        return {index: self._entries[index] for index in sorted(self._entries)}

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[T]:
        return (self[index] for index in range(self._length))

    def __contains__(self, index: object) -> bool:
        return isinstance(index, int) and 0 <= index < self._length

    def get(self, index: int) -> T:
        if index < 0 or index >= self._length:
            raise IndexOutOfBoundsError(f"Index out of range. Index: {index} Length: {self._length}")
        return self._entries.get(index, self._default_value)

    def set(self, index: int, value: T) -> None:
        if index < 0 or index >= self._length:
            raise IndexOutOfBoundsError(f"Index out of range. Index: {index} Length: {self._length}")
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        if value == self._default_value:
            self._entries.pop(index, None)
        else:
            self._entries[index] = value

    def __getitem__(self, index: int) -> T:
        return self.get(index)

    def __setitem__(self, index: int, value: T) -> None:
        self.set(index, value)

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, prototype: T) -> SparseArray[T]:
        decoded_length = UnsignedInteger.read_from(bit_input_stream, 32).value
        if decoded_length < 0 or decoded_length > _MAXIMUM_LENGTH:
            raise InvalidArgumentError(f"Sparse array length out of range: {decoded_length}")
        decoded_default = read_like(prototype, bit_input_stream)
        decoded_entries = SparseArraySupport.read_entries(
            bit_input_stream,
            prototype,
            decoded_length,
        )
        decoded: SparseArray[T] = cls(prototype, decoded_length, decoded_default)
        decoded._entries = decoded_entries
        return decoded

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        UnsignedInteger(self._length, 32).write_to(bit_output_stream)
        self._default_value.write_to(bit_output_stream)
        SparseArraySupport.write_entries(bit_output_stream, self._entries)

    def __repr__(self) -> str:
        return (
            f"SparseArray({self._prototype!r}, length={self._length}, "
            f"default={self._default_value!r}, entries={self.entries!r})"
        )


__all__ = ["SparseArray"]
