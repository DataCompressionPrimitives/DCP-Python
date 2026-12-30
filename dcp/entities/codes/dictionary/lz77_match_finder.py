"""LZ77 sliding-window match finder using 3-byte hash chains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike

_HASH_BITS = 16
_HASH_SIZE = 1 << _HASH_BITS
_HASH_MULTIPLIER = 0x1E35A7BD
_MASK_32 = 0xFFFFFFFF


@dataclass(frozen=True)
class Match:
    """Longest match result: match length and backward distance."""

    length: int = 0
    distance: int = 0
    NONE: ClassVar[Match]

    def found(self) -> bool:
        return self.length > 0

    @property
    def is_found(self) -> bool:
        return self.length > 0


_Match = Match
_MatchType = _Match


class Lz77MatchFinder:
    """Find the longest earlier match at a position in a byte sequence."""

    Match: ClassVar[type[_Match]] = _MatchType

    def __init__(
        self,
        input: BytesLike | None,
        window_size: int,
        minimum_match: int,
        maximum_match: int,
        chain_limit: int = 64,
    ) -> None:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        if window_size < 1 or minimum_match < 1 or maximum_match < minimum_match or chain_limit < 1:
            raise InvalidArgumentError("Invalid LZ77 match finder parameters.")
        self._input = bytes(input)
        self._window_size = window_size
        self._minimum_match = minimum_match
        self._maximum_match = maximum_match
        self._chain_limit = chain_limit
        self._head = [-1] * _HASH_SIZE
        self._previous = [-1] * len(self._input)

    def find_longest_match(self, position: int) -> _Match:
        if position < 0 or position >= len(self._input):
            raise InvalidArgumentError(f"Position out of range: {position}")
        if position + 3 > len(self._input):
            return _Match.NONE
        maximum_length = min(self._maximum_match, len(self._input) - position)
        best_length = 0
        best_distance = 0
        candidate = self._head[self._hash(position)]
        chain = 0
        while candidate >= 0 and chain < self._chain_limit:
            if candidate < position and position - candidate <= self._window_size:
                if self._input[candidate + best_length] == self._input[position + best_length]:
                    length = 0
                    while length < maximum_length and self._input[candidate + length] == self._input[position + length]:
                        length += 1
                    if length > best_length:
                        best_length = length
                        best_distance = position - candidate
                        if length == maximum_length:
                            break
            candidate = self._previous[candidate]
            chain += 1
        if best_length >= self._minimum_match:
            return _Match(best_length, best_distance)
        return _Match.NONE

    def insert(self, position: int) -> None:
        if position < 0 or position >= len(self._input):
            raise InvalidArgumentError(f"Position out of range: {position}")
        if position + 3 > len(self._input):
            return
        hash_value = self._hash(position)
        self._previous[position] = self._head[hash_value]
        self._head[hash_value] = position

    def _hash(self, position: int) -> int:
        value = (self._input[position] << 16) | (self._input[position + 1] << 8) | self._input[position + 2]
        return ((value * _HASH_MULTIPLIER) & _MASK_32) >> (32 - _HASH_BITS)


Match.NONE = Match(0, 0)
Lz77Match = Match
