"""Rank/select bit vector over 64-bit words."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import overload

from dcp.entities.constants import MASK_64
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError


class RankSelectBitVector:
    """Bit vector supporting rank (prefix counts) and select (occurrence positions)."""

    def __init__(self, bits: Iterable[bool]) -> None:
        if bits is None:
            raise InvalidArgumentError("Bits must not be null.")
        values = [bool(bit) for bit in bits]
        length = len(values)
        word_count = (length + 63) // 64
        words = [0] * word_count
        for index, bit in enumerate(values):
            if bit:
                words[index >> 6] |= 1 << (index & 63)
        word_ranks = [0] * (word_count + 1)
        for word_index, word in enumerate(words):
            word_ranks[word_index + 1] = word_ranks[word_index] + word.bit_count()
        self._length = length
        self._words: tuple[int, ...] = tuple(words)
        self._word_ranks: tuple[int, ...] = tuple(word_ranks)

    @property
    def length(self) -> int:
        return self._length

    @property
    def cardinality(self) -> int:
        return self._word_ranks[-1]

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[bool]:
        for index in range(self._length):
            yield bool((self._words[index >> 6] >> (index & 63)) & 1)

    @overload
    def __getitem__(self, index: int) -> bool: ...

    @overload
    def __getitem__(self, index: slice) -> list[bool]: ...

    def __getitem__(self, index: int | slice) -> bool | list[bool]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(self._length))]
        self._validate_index(index)
        return bool((self._words[index >> 6] >> (index & 63)) & 1)

    def get(self, index: int) -> bool:
        return self[index]

    def rank1(self, position: int) -> int:
        self._validate_position(position)
        if position == 0:
            return 0
        word_index = (position - 1) >> 6
        used = position - (word_index << 6)
        mask = MASK_64 if used == 64 else (1 << used) - 1
        return self._word_ranks[word_index] + (self._words[word_index] & mask).bit_count()

    def rank0(self, position: int) -> int:
        return position - self.rank1(position)

    def rank(self, bit: bool, position: int) -> int:
        return self.rank1(position) if bit else self.rank0(position)

    def select1(self, occurrence: int) -> int:
        return self._select(True, occurrence)

    def select0(self, occurrence: int) -> int:
        return self._select(False, occurrence)

    def select(self, bit: bool, occurrence: int) -> int:
        return self._select(bit, occurrence)

    def _select(self, one: bool, occurrence: int) -> int:
        total = self.rank1(self._length) if one else self.rank0(self._length)
        if occurrence < 1 or occurrence > total:
            raise InvalidArgumentError(f"Select occurrence out of range: {occurrence} Total: {total}")
        low = 0
        high = len(self._words) - 1
        while low < high:
            middle = (low + high) >> 1
            if self._count_up_to_word(one, middle) >= occurrence:
                high = middle
            else:
                low = middle + 1
        word_index = low
        remaining = occurrence - self._count_up_to_word(one, word_index - 1)
        word = self._words[word_index] if one else (~self._words[word_index]) & MASK_64
        if not one and word_index == len(self._words) - 1 and (self._length & 63) != 0:
            word &= (1 << (self._length & 63)) - 1
        for _ in range(1, remaining):
            word &= word - 1
        trailing_zeros = (word & -word).bit_length() - 1
        return (word_index << 6) + trailing_zeros

    def _count_up_to_word(self, one: bool, word_index: int) -> int:
        if word_index < 0:
            return 0
        ones = self._word_ranks[word_index + 1]
        bits = min(self._length, (word_index + 1) << 6)
        return ones if one else bits - ones

    def _validate_index(self, index: int) -> None:
        if index < 0 or index >= self._length:
            raise IndexOutOfBoundsError(f"Index out of range: {index}")

    def _validate_position(self, position: int) -> None:
        if position < 0 or position > self._length:
            raise IndexOutOfBoundsError(f"Position out of range: {position}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RankSelectBitVector):
            return NotImplemented
        return self._length == other._length and self._words == other._words

    def __repr__(self) -> str:
        bits = "".join("1" if bit else "0" for bit in self)
        return f"RankSelectBitVector({bits!r})"


__all__ = ["RankSelectBitVector"]
