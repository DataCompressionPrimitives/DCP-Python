"""Insertion-ordered map SerDe for serializable keys and values."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from typing import Generic, TypeVar

from dcp.entities.array._support import read_like
from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

K = TypeVar("K", bound=BitStreamSerializable)
V = TypeVar("V", bound=BitStreamSerializable)
_MAXIMUM_COUNT = (1 << 31) - 1


class MapSerDe(
    BitStreamSerializable,
    MutableMapping[K, V],
    Generic[K, V],
):
    """Insertion-ordered map whose keys and values serialize through prototypes."""

    def __init__(self, key_prototype: K, value_prototype: V) -> None:
        if key_prototype is None:
            raise InvalidArgumentError("Key prototype must not be null.")
        if value_prototype is None:
            raise InvalidArgumentError("Value prototype must not be null.")
        self._key_prototype = key_prototype
        self._value_prototype = value_prototype
        self._entries: dict[K, V] = {}

    @property
    def key_prototype(self) -> K:
        return self._key_prototype

    @property
    def value_prototype(self) -> V:
        return self._value_prototype

    @property
    def entries(self) -> list[tuple[K, V]]:
        return list(self._entries.items())

    @property
    def size(self) -> int:
        return len(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[K]:
        return iter(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def put(self, key: K, value: V) -> V | None:
        if key is None or value is None:
            raise InvalidArgumentError("Map key and value must not be null.")
        if key in self._entries:
            previous = self._entries[key]
            self._entries[key] = value
            return previous
        self._entries[key] = value
        return None

    def __getitem__(self, key: K) -> V:
        if key not in self._entries:
            raise KeyError(key)
        return self._entries[key]

    def __setitem__(self, key: K, value: V) -> None:
        self.put(key, value)

    def __delitem__(self, key: K) -> None:
        if key not in self._entries:
            raise KeyError(key)
        del self._entries[key]

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        key_prototype: K,
        value_prototype: V,
    ) -> MapSerDe[K, V]:
        count = UnsignedInteger.read_from(bit_input_stream, 32).value
        if count < 0 or count > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Map count out of range: {count}")
        decoded = cls(key_prototype, value_prototype)
        for _ in range(count):
            key = read_like(key_prototype, bit_input_stream)
            value = read_like(value_prototype, bit_input_stream)
            decoded.put(key, value)
        return decoded

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        UnsignedInteger(len(self._entries), 32).write_to(bit_output_stream)
        for key, value in self._entries.items():
            key.write_to(bit_output_stream)
            value.write_to(bit_output_stream)

    def __repr__(self) -> str:
        return f"MapSerDe({self._key_prototype!r}, {self._value_prototype!r}, {self.entries!r})"


__all__ = ["MapSerDe"]
