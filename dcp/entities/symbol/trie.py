"""Generic token trie with exact, prefix and longest-prefix queries."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from typing import Generic, TypeVar, cast

from dcp.errors import InvalidArgumentError

T = TypeVar("T", bound=Hashable)


class _Node(Generic[T]):
    __slots__ = ("children", "terminal", "value")

    def __init__(self) -> None:
        self.children: dict[T, _Node[T]] = {}
        self.terminal = False
        self.value = -1


class Trie(Generic[T]):
    """Token trie with insertion, lookup, prefix and longest-prefix search."""

    def __init__(self) -> None:
        self._root: _Node[T] = _Node()
        self._size = 0

    @staticmethod
    def _as_sequence(value: Sequence[T] | Iterable[T]) -> Sequence[T]:
        if value is None:
            raise InvalidArgumentError("Value must not be null.")
        if isinstance(value, Sequence):
            return value
        return tuple(value)

    def insert(
        self,
        value: Sequence[T] | Iterable[T],
        length: int | None = None,
        code: int = -1,
    ) -> None:
        tokens = self._as_sequence(value)
        actual_length = len(tokens) if length is None else length
        if actual_length < 0 or actual_length > len(tokens):
            raise InvalidArgumentError(f"Invalid sequence length: {actual_length}")
        node = self._root
        for index in range(actual_length):
            token = tokens[index]
            if token is None:
                raise InvalidArgumentError("Trie tokens must not be null.")
            child = node.children.get(token)
            if child is None:
                child = _Node()
                node.children[token] = child
            node = child
        if not node.terminal:
            node.terminal = True
            self._size += 1
        node.value = code

    def _find_node(
        self,
        tokens: Sequence[T],
        length: int,
    ) -> _Node[T] | None:
        if length < 0 or length > len(tokens):
            return None
        node = self._root
        for index in range(length):
            token = tokens[index]
            if token is None:
                return None
            child = node.children.get(token)
            if child is None:
                return None
            node = child
        return node

    def contains(self, value: Sequence[T] | Iterable[T]) -> bool:
        if value is None:
            return False
        tokens = self._as_sequence(value)
        node = self._find_node(tokens, len(tokens))
        return node is not None and node.terminal

    def starts_with(self, prefix: Sequence[T] | Iterable[T]) -> bool:
        if prefix is None:
            return False
        tokens = self._as_sequence(prefix)
        return self._find_node(tokens, len(tokens)) is not None

    def code_for(
        self,
        value: Sequence[T] | Iterable[T],
        length: int | None = None,
    ) -> int:
        if value is None:
            return -1
        tokens = self._as_sequence(value)
        actual_length = len(tokens) if length is None else length
        node = self._find_node(tokens, actual_length)
        if node is not None and node.terminal:
            return node.value
        return -1

    def longest_prefix_length(
        self,
        input_value: Sequence[T] | Iterable[T],
        offset: int = 0,
    ) -> int:
        if input_value is None:
            raise InvalidArgumentError("Invalid input or offset.")
        tokens = self._as_sequence(input_value)
        if offset < 0 or offset > len(tokens):
            raise InvalidArgumentError("Invalid input or offset.")
        node = self._root
        matched = 0
        while offset + matched < len(tokens):
            token = tokens[offset + matched]
            if token is None:
                break
            child = node.children.get(token)
            if child is None:
                break
            node = child
            matched += 1
        return matched

    def clear(self) -> None:
        self._root = _Node()
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return self._size

    def __contains__(self, value: object) -> bool:
        if value is None:
            return False
        if not isinstance(value, Iterable):
            return False
        return self.contains(cast(Iterable[T], value))

    def __repr__(self) -> str:
        return f"Trie(size={self._size})"


__all__ = ["Trie"]
