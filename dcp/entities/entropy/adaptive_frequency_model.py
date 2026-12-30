"""Shared adaptive order-0 frequency model over byte symbols."""

from __future__ import annotations

from typing import List

from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError


class AdaptiveFrequencyModel:
    """Adaptive order-0 frequency model initialized uniformly over 256 bytes."""

    SYMBOL_COUNT = 256
    RESCALE_THRESHOLD = 1 << 15

    def __init__(self) -> None:
        self._frequencies: List[int] = [1] * self.SYMBOL_COUNT
        self._total = self.SYMBOL_COUNT

    @property
    def total(self) -> int:
        """Current sum of all symbol frequencies."""

        return self._total

    def frequency(self, symbol: int) -> int:
        """Return the frequency of ``symbol``."""

        self._validate_symbol(symbol)
        return self._frequencies[symbol]

    def cumulative(self, symbol: int) -> int:
        """Return the cumulative frequency of all symbols below ``symbol``."""

        if symbol < 0 or symbol > self.SYMBOL_COUNT:
            raise IndexOutOfBoundsError(f"Symbol index out of bounds. Symbol: {symbol}, Size: {self.SYMBOL_COUNT}")
        return sum(self._frequencies[:symbol])

    def symbol_for_value(self, value: int) -> int:
        """Return the symbol whose interval contains ``value``."""

        cumulative = 0
        for symbol, frequency in enumerate(self._frequencies):
            next_value = cumulative + frequency
            if value < next_value:
                return symbol
            cumulative = next_value
        raise InvalidArgumentError(f"Adaptive model value out of range. Value: {value}")

    def update(self, symbol: int) -> None:
        """Record one occurrence of ``symbol`` and rescale when necessary."""

        self._validate_symbol(symbol)
        self._frequencies[symbol] += 1
        self._total += 1
        if self._total >= self.RESCALE_THRESHOLD:
            self._total = 0
            for index in range(self.SYMBOL_COUNT):
                self._frequencies[index] = (self._frequencies[index] + 1) >> 1
                self._total += self._frequencies[index]

    def _validate_symbol(self, symbol: int) -> None:
        if symbol < 0 or symbol >= self.SYMBOL_COUNT:
            raise IndexOutOfBoundsError(f"Symbol index out of bounds. Symbol: {symbol}, Size: {self.SYMBOL_COUNT}")
