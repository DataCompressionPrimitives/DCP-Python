"""Bijective interning registry for unique symbol instances."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator
from typing import Generic, TypeVar

from dcp.entities.symbol.symbol import Symbol
from dcp.errors import InvalidArgumentError

K = TypeVar("K", bound=Hashable)
S = TypeVar("S", bound=Symbol)


class SymbolIterator(Generic[K, S], Iterator[S]):
    """Lazily intern keys from an iterator through a symbol multiton."""

    def __init__(
        self,
        multiton: SymbolMultiton[K, S],
        keys: Iterable[K],
    ) -> None:
        if multiton is None or keys is None:
            raise InvalidArgumentError("Multiton and key iterator must not be null.")
        self._multiton = multiton
        self._keys = iter(keys)

    def __iter__(self) -> SymbolIterator[K, S]:
        return self

    def __next__(self) -> S:
        key = next(self._keys)
        return self._multiton.intern(key)


class SymbolMultiton(Generic[K, S]):
    """Registry maintaining a bijection between keys and unique symbols."""

    def __init__(self, creator: Callable[[K], S]) -> None:
        if creator is None:
            raise InvalidArgumentError("Symbol creator must not be null.")
        self._creator = creator
        self._symbol_by_key: dict[K, S] = {}
        self._key_by_symbol_identity: dict[int, K] = {}

    def intern(self, key: K) -> S:
        if key is None:
            raise InvalidArgumentError("Symbol key must not be null.")
        existing = self._symbol_by_key.get(key)
        if existing is not None:
            return existing
        created = self._creator(key)
        if created is None:
            raise InvalidArgumentError("Symbol creator returned null.")
        identity = id(created)
        if identity in self._key_by_symbol_identity:
            raise InvalidArgumentError("Symbol creator reused an existing symbol.")
        self._symbol_by_key[key] = created
        self._key_by_symbol_identity[identity] = key
        return created

    def get(self, key: K) -> S | None:
        return self._symbol_by_key.get(key)

    def key_of(self, symbol: S) -> K:
        identity = id(symbol)
        if identity not in self._key_by_symbol_identity:
            raise InvalidArgumentError("Symbol is not registered in this multiton.")
        return self._key_by_symbol_identity[identity]

    def contains(self, symbol: S) -> bool:
        return id(symbol) in self._key_by_symbol_identity

    def contains_key(self, key: K) -> bool:
        return key in self._symbol_by_key

    @property
    def size(self) -> int:
        return len(self._symbol_by_key)

    @property
    def symbols(self) -> list[S]:
        return list(self._symbol_by_key.values())

    def __len__(self) -> int:
        return len(self._symbol_by_key)

    def __iter__(self) -> Iterator[S]:
        return iter(self.symbols)

    def __contains__(self, key: object) -> bool:
        return key in self._symbol_by_key

    def iterator(self, keys: Iterable[K]) -> SymbolIterator[K, S]:
        return SymbolIterator(self, keys)

    def __repr__(self) -> str:
        return f"SymbolMultiton(size={len(self._symbol_by_key)})"


__all__ = ["SymbolIterator", "SymbolMultiton"]
