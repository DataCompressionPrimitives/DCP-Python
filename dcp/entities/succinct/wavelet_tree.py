"""Wavelet tree over non-negative integers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import overload

from dcp.entities.succinct.rank_select_bit_vector import RankSelectBitVector
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError


class _Node:
    __slots__ = ("bits", "high", "low", "one", "zero")

    def __init__(
        self,
        low: int,
        high: int,
        bits: RankSelectBitVector | None,
        zero: _Node | None,
        one: _Node | None,
    ) -> None:
        self.low = low
        self.high = high
        self.bits = bits
        self.zero = zero
        self.one = one

    @property
    def is_leaf(self) -> bool:
        return self.low == self.high


class WaveletTree:
    """Wavelet tree supporting access, rank, range-count and quantile queries."""

    def __init__(self, values: Iterable[int]) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        materialized: list[int] = []
        maximum = 0
        for raw_value in values:
            if isinstance(raw_value, bool) or not isinstance(raw_value, int):
                raise InvalidArgumentError("Wavelet values must be integers.")
            if raw_value < 0:
                raise InvalidArgumentError(f"Negative wavelet value: {raw_value}")
            maximum = max(maximum, raw_value)
            materialized.append(raw_value)
        self._length = len(materialized)
        self._max_value = maximum
        self._root: _Node | None = None if self._length == 0 else self._build(materialized, 0, maximum)

    @property
    def size(self) -> int:
        return self._length

    @property
    def max_value(self) -> int:
        return self._max_value

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> int:
        return self.access(index)

    def access(self, index: int) -> int:
        if index < 0 or index >= self._length:
            raise IndexOutOfBoundsError(f"Access index out of range: {index}")
        node = self._root
        if node is None:
            raise InvalidStateError("Wavelet tree is empty.")
        position = index
        while not node.is_leaf:
            bits = self._bits_of(node)
            if bits.get(position):
                position = bits.rank1(position)
                node = self._required_child(node.one)
            else:
                position = bits.rank0(position)
                node = self._required_child(node.zero)
        return node.low

    def rank(self, value: int, position: int) -> int:
        if position < 0 or position > self._length:
            raise IndexOutOfBoundsError(f"Rank position out of range: {position}")
        root = self._root
        if root is None or value < root.low or value > root.high:
            return 0
        node = root
        current_position = position
        while not node.is_leaf:
            middle = node.low + (node.high - node.low) // 2
            bits = self._bits_of(node)
            if value <= middle:
                current_position = bits.rank0(current_position)
                child = node.zero
            else:
                current_position = bits.rank1(current_position)
                child = node.one
            if child is None:
                return 0
            node = child
        return current_position

    @overload
    def range_count(self, value: int, left: int, right: int, /) -> int: ...

    @overload
    def range_count(
        self,
        low_inclusive: int,
        high_inclusive: int,
        left: int,
        right: int,
        /,
    ) -> int: ...

    def range_count(
        self,
        first: int,
        second: int,
        third: int,
        fourth: int | None = None,
        /,
    ) -> int:
        if fourth is None:
            return self.rank(first, third) - self.rank(first, second)
        low_inclusive = first
        high_inclusive = second
        left = third
        right = fourth
        if low_inclusive > high_inclusive:
            raise InvalidArgumentError("Range low must not exceed high.")
        self._validate_range(left, right)
        root = self._root
        if root is None or high_inclusive < 0 or low_inclusive > self._max_value:
            return 0
        return self._count_less_or_equal(root, high_inclusive, left, right) - self._count_less_or_equal(
            root, low_inclusive - 1, left, right
        )

    def quantile(self, left: int, right: int, k: int) -> int:
        self._validate_range(left, right)
        root = self._root
        if root is None or k < 0 or k >= right - left:
            raise InvalidArgumentError(f"Quantile k out of range: {k} Range size: {right - left}")
        node = root
        current_left = left
        current_right = right
        remaining = k
        while not node.is_leaf:
            bits = self._bits_of(node)
            zero_left = bits.rank0(current_left)
            zero_right = bits.rank0(current_right)
            zero_count = zero_right - zero_left
            if remaining < zero_count:
                current_left = zero_left
                current_right = zero_right
                node = self._required_child(node.zero)
            else:
                remaining -= zero_count
                current_left = bits.rank1(current_left)
                current_right = bits.rank1(current_right)
                node = self._required_child(node.one)
        return node.low

    def _validate_range(self, left: int, right: int) -> None:
        if left < 0 or right < left or right > self._length:
            raise IndexOutOfBoundsError(f"Range out of bounds. Left: {left} Right: {right} Length: {self._length}")

    @staticmethod
    def _bits_of(node: _Node) -> RankSelectBitVector:
        bits = node.bits
        if bits is None:
            raise InvalidStateError("Wavelet tree node is missing bits.")
        return bits

    @staticmethod
    def _required_child(child: _Node | None) -> _Node:
        if child is None:
            raise InvalidStateError("Wavelet tree child is missing.")
        return child

    @staticmethod
    def _count_less_or_equal(
        node: _Node | None,
        value: int,
        left: int,
        right: int,
    ) -> int:
        if node is None or left >= right or value < node.low:
            return 0
        if node.high <= value:
            return right - left
        if node.is_leaf:
            return right - left if node.low <= value else 0
        bits = WaveletTree._bits_of(node)
        zero_left = bits.rank0(left)
        zero_right = bits.rank0(right)
        one_left = bits.rank1(left)
        one_right = bits.rank1(right)
        return WaveletTree._count_less_or_equal(
            node.zero, value, zero_left, zero_right
        ) + WaveletTree._count_less_or_equal(node.one, value, one_left, one_right)

    @staticmethod
    def _build(values: list[int], low: int, high: int) -> _Node:
        if low == high:
            return _Node(low, high, None, None, None)
        middle = low + (high - low) // 2
        bits: list[bool] = []
        zeros = 0
        for value in values:
            is_one = value > middle
            bits.append(is_one)
            if not is_one:
                zeros += 1
        zero_values: list[int] = []
        one_values: list[int] = []
        for value in values:
            if value > middle:
                one_values.append(value)
            else:
                zero_values.append(value)
        zero = None if zeros == 0 else WaveletTree._build(zero_values, low, middle)
        one = None if not one_values else WaveletTree._build(one_values, middle + 1, high)
        return _Node(low, high, RankSelectBitVector(bits), zero, one)

    def __repr__(self) -> str:
        return f"WaveletTree(size={self._length}, max_value={self._max_value})"


__all__ = ["WaveletTree"]
