"""Normalized ANS frequency table and cumulative table helpers."""

from __future__ import annotations

from typing import List, Sequence

from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError


class AnsFrequencyTable:
    """Helpers for normalizing symbol counts into a fixed-point ANS table."""

    SYMBOL_COUNT = 256
    SCALE_BITS = 12
    TOTAL_FREQUENCY = 1 << SCALE_BITS

    @staticmethod
    def normalize(counts: Sequence[int], total_count: int) -> List[int]:
        """Normalize symbol counts so the resulting frequencies sum to 4096."""

        if len(counts) < AnsFrequencyTable.SYMBOL_COUNT:
            raise IndexOutOfBoundsError(
                f"Count table too short. Size: {len(counts)}, Required: {AnsFrequencyTable.SYMBOL_COUNT}"
            )
        if total_count == 0:
            raise InvalidArgumentError("Total count must not be zero.")

        frequencies = [0] * AnsFrequencyTable.SYMBOL_COUNT
        present_symbols = [symbol for symbol in range(AnsFrequencyTable.SYMBOL_COUNT) if counts[symbol] > 0]
        if len(present_symbols) == 1:
            frequencies[present_symbols[0]] = AnsFrequencyTable.TOTAL_FREQUENCY
            return frequencies
        if not present_symbols:
            raise InvalidArgumentError("No symbols with positive count.")

        total = 0
        for symbol in present_symbols:
            quotient = (counts[symbol] * AnsFrequencyTable.TOTAL_FREQUENCY) // total_count
            frequency = max(1, quotient)
            frequencies[symbol] = frequency
            total += frequency

        while total < AnsFrequencyTable.TOTAL_FREQUENCY:
            best_symbol = present_symbols[0]
            for symbol in present_symbols:
                if counts[symbol] > counts[best_symbol] or (
                    counts[symbol] == counts[best_symbol] and symbol < best_symbol
                ):
                    best_symbol = symbol
            frequencies[best_symbol] += 1
            total += 1

        while total > AnsFrequencyTable.TOTAL_FREQUENCY:
            best_symbol = -1
            for symbol in present_symbols:
                if frequencies[symbol] > 1 and (
                    best_symbol == -1
                    or frequencies[symbol] > frequencies[best_symbol]
                    or (frequencies[symbol] == frequencies[best_symbol] and symbol < best_symbol)
                ):
                    best_symbol = symbol
            if best_symbol == -1:
                raise InvalidStateError("Unable to normalize ANS frequencies.")
            frequencies[best_symbol] -= 1
            total -= 1

        return frequencies

    @staticmethod
    def cumulative(frequencies: Sequence[int]) -> List[int]:
        """Return the cumulative frequency before each symbol."""

        if len(frequencies) < AnsFrequencyTable.SYMBOL_COUNT:
            raise IndexOutOfBoundsError(
                f"Frequency table too short. Size: {len(frequencies)}, Required: {AnsFrequencyTable.SYMBOL_COUNT}"
            )
        cumulative = [0] * AnsFrequencyTable.SYMBOL_COUNT
        total = 0
        for symbol in range(AnsFrequencyTable.SYMBOL_COUNT):
            cumulative[symbol] = total
            total += frequencies[symbol]
        return cumulative
