"""Unique derivable symbol base class and occurrence state."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from dcp.entities.bit import BitStreamSerializable


@dataclass
class SymbolState:
    """Mutable occurrence counter paired with an immutable symbol index."""

    index_value: int = 0
    occurrences: int = 0

    def increment_and_get(self) -> int:
        self.occurrences += 1
        return self.occurrences

    @property
    def number_of_occurrences(self) -> int:
        return self.occurrences

    @property
    def number_of_occurences(self) -> int:
        return self.occurrences

    @property
    def key(self) -> int:
        return self.index_value


class Symbol(BitStreamSerializable, ABC):
    """Abstract base for unique derivable symbols with occurrence tracking."""

    def __init__(self, index_value: int) -> None:
        self._state = SymbolState(index_value)

    @property
    def symbol_state(self) -> SymbolState:
        return self._state

    @property
    def state(self) -> SymbolState:
        return self._state

    @property
    def index_value(self) -> int:
        return self._state.index_value

    @property
    def key(self) -> int:
        return self._state.key

    @property
    def number_of_occurrences(self) -> int:
        return self._state.occurrences

    @property
    def number_of_occurences(self) -> int:
        return self._state.occurrences

    def increment_and_get(self) -> int:
        return self._state.increment_and_get()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.index_value})"


__all__ = ["Symbol", "SymbolState"]
