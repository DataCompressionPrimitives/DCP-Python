"""Fixed-sequence serializable array with Pythonic sequence behaviour."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar, overload

from dcp.entities.array._support import read_like
from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives import UnsignedInteger
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

T = TypeVar("T", bound=BitStreamSerializable)
_MAXIMUM_COUNT = (1 << 31) - 1


class Array(BitStreamSerializable, Generic[T]):
    """A fixed-sequence array of serializable values sharing one prototype."""

    def __init__(self, prototype: T, values: Iterable[T] | None = None) -> None:
        if prototype is None:
            raise InvalidArgumentError("Prototype must not be null.")
        self._prototype = prototype
        self._values: list[T] = []
        if values is not None:
            for value in values:
                self.append(value)

    @property
    def prototype(self) -> T:
        return self._prototype

    @property
    def values(self) -> list[T]:
        return list(self._values)

    @property
    def size(self) -> int:
        return len(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[T]:
        return iter(self._values)

    def __contains__(self, value: object) -> bool:
        return value in self._values

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> list[T]: ...

    def __getitem__(self, index: int | slice) -> T | list[T]:
        if isinstance(index, slice):
            return self._values[index]
        if index < 0 or index >= len(self._values):
            raise IndexOutOfBoundsError(f"Array index out of range: {index} Size: {len(self._values)}")
        return self._values[index]

    def get(self, index: int) -> T:
        return self[index]

    def append(self, value: T) -> None:
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        self._values.append(value)

    def add(self, value: T) -> None:
        self.append(value)

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream, prototype: T) -> Array[T]:
        count = UnsignedInteger.read_from(bit_input_stream, 32).value
        if count < 0 or count > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Array count out of range: {count}")
        decoded_values: list[T] = []
        for _ in range(count):
            decoded_values.append(read_like(prototype, bit_input_stream))
        return cls(prototype, decoded_values)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        UnsignedInteger(len(self._values), 32).write_to(bit_output_stream)
        for value in self._values:
            value.write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Array):
            return NotImplemented
        return self._prototype == other._prototype and self._values == other._values

    def __repr__(self) -> str:
        return f"Array({self._prototype!r}, {self._values!r})"


__all__ = ["Array"]
