"""String trie with insertion-order binary serialization."""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives import UnsignedInteger
from dcp.entities.symbol.trie import Trie
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAXIMUM_COUNT = (1 << 31) - 1


class StringTrie(BitStreamSerializable):
    """Trie of strings with insertion-ordered word serialization."""

    def __init__(self) -> None:
        self._trie: Trie[str] = Trie()
        self._words: dict[str, None] = {}

    def insert(self, value: str) -> None:
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        self._trie.insert(value)
        if value not in self._words:
            self._words[value] = None

    def contains(self, value: str) -> bool:
        if value is None:
            return False
        return self._trie.contains(value)

    def starts_with(self, prefix: str) -> bool:
        if prefix is None:
            return False
        return self._trie.starts_with(prefix)

    def code_for(self, value: str, length: int | None = None) -> int:
        if value is None:
            return -1
        return self._trie.code_for(value, length)

    def longest_prefix_length(self, value: str, offset: int = 0) -> int:
        return self._trie.longest_prefix_length(value, offset)

    def clear(self) -> None:
        self._trie.clear()
        self._words.clear()

    @property
    def size(self) -> int:
        return self._trie.size

    @property
    def words(self) -> list[str]:
        return list(self._words)

    def __len__(self) -> int:
        return self._trie.size

    def __iter__(self) -> Iterator[str]:
        return iter(self._words)

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, str):
            return False
        return self.contains(value)

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> StringTrie:
        count = UnsignedInteger.read_from(bit_input_stream, 32).value
        if count < 0 or count > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Trie word count out of range: {count}")
        trie = cls()
        for _ in range(count):
            byte_length = UnsignedInteger.read_from(bit_input_stream, 32).value
            if byte_length < 0 or byte_length > _MAXIMUM_COUNT:
                raise InvalidArgumentError(f"Trie word byte length out of range: {byte_length}")
            data = bytes(UnsignedInteger.read_from(bit_input_stream, 8).value for _ in range(byte_length))
            trie.insert(data.decode("utf-8", errors="replace"))
        return trie

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        UnsignedInteger(len(self._words), 32).write_to(bit_output_stream)
        for word in self._words:
            encoded = word.encode("utf-8")
            UnsignedInteger(len(encoded), 32).write_to(bit_output_stream)
            for value in encoded:
                UnsignedInteger(value & 0xFF, 8).write_to(bit_output_stream)

    def __repr__(self) -> str:
        return f"StringTrie({cast(list[str], self.words)!r})"


__all__ = ["StringTrie"]
