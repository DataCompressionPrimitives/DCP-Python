"""Compressed-domain queries over wavelet trees, bit vectors and roaring bitmaps."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from typing import Protocol, cast, overload

from dcp.entities.succinct.rank_select_bit_vector import RankSelectBitVector
from dcp.entities.succinct.wavelet_tree import WaveletTree
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError


class _BitmapLike(Protocol):
    """Structural contract for ``dcp.entities.codes.RoaringBitmap``."""

    def to_list(self) -> list[int]: ...

    def contains(self, value: int) -> bool: ...


def _bitmap_values(bitmap: _BitmapLike) -> list[int]:
    to_list = getattr(bitmap, "to_list", None)
    values: object
    if callable(to_list):
        values = cast(Callable[[], object], to_list)()
    else:
        to_array = getattr(bitmap, "to_array", None)
        if not callable(to_array):
            raise InvalidArgumentError("Roaring bitmap must provide to_list() or to_array().")
        values = cast(Callable[[], object], to_array)()
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, bytearray)):
        raise InvalidArgumentError("Roaring bitmap values must be iterable.")
    result: list[int] = []
    for value in cast(Iterable[object], values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidArgumentError("Roaring bitmap values must be integers.")
        result.append(value)
    return result


class CompressedQuerySupport:
    """Stateless range-count, quantile and equality-filter query helpers."""

    @staticmethod
    @overload
    def range_count(
        tree: WaveletTree,
        low_inclusive: int,
        high_inclusive: int,
        left: int,
        right: int,
        /,
    ) -> int: ...

    @staticmethod
    @overload
    def range_count(
        bitmap: _BitmapLike,
        low_inclusive: int,
        high_inclusive: int,
        /,
    ) -> int: ...

    @staticmethod
    def range_count(
        query: WaveletTree | _BitmapLike | None,
        low_inclusive: int,
        high_inclusive: int,
        left: int | None = None,
        right: int | None = None,
        /,
    ) -> int:
        if isinstance(query, WaveletTree):
            if left is None or right is None:
                raise InvalidArgumentError("Wavelet tree range query requires left and right.")
            return query.range_count(low_inclusive, high_inclusive, left, right)
        if query is None:
            if left is None and right is None:
                raise InvalidArgumentError("Roaring bitmap must not be null.")
            raise InvalidArgumentError("Wavelet tree must not be null.")
        if left is not None or right is not None:
            raise InvalidArgumentError("Wavelet tree must not be null.")
        if low_inclusive > high_inclusive:
            raise InvalidArgumentError("Range low must not exceed high.")
        values = _bitmap_values(query)
        return bisect_right(values, high_inclusive) - bisect_left(values, low_inclusive)

    @staticmethod
    @overload
    def quantile(
        tree: WaveletTree,
        left: int,
        right: int,
        k: int,
        /,
    ) -> int: ...

    @staticmethod
    @overload
    def quantile(bitmap: _BitmapLike, k: int, /) -> int: ...

    @staticmethod
    def quantile(
        query: WaveletTree | _BitmapLike | None,
        first: int,
        second: int | None = None,
        third: int | None = None,
        /,
    ) -> int:
        if isinstance(query, WaveletTree):
            if second is None or third is None:
                raise InvalidArgumentError("Wavelet tree quantile requires left, right and k.")
            return query.quantile(first, second, third)
        if query is None:
            if second is None and third is None:
                raise InvalidArgumentError("Roaring bitmap must not be null.")
            raise InvalidArgumentError("Wavelet tree must not be null.")
        if second is not None or third is not None:
            raise InvalidArgumentError("Wavelet tree must not be null.")
        values = _bitmap_values(query)
        if first < 0 or first >= len(values):
            raise InvalidArgumentError(f"Bitmap quantile out of range: {first} Size: {len(values)}")
        return values[first]

    @staticmethod
    def equality_count(
        tree: WaveletTree | None,
        value: int,
        left: int,
        right: int,
    ) -> int:
        if tree is None:
            raise InvalidArgumentError("Wavelet tree must not be null.")
        if left < 0 or right < left or right > len(tree):
            raise IndexOutOfBoundsError("Wavelet query range is out of bounds.")
        return tree.range_count(value, left, right)

    @staticmethod
    @overload
    def equality_filter(tree: WaveletTree, value: int, /) -> list[int]: ...

    @staticmethod
    @overload
    def equality_filter(
        vector: RankSelectBitVector,
        bit: bool,
        /,
    ) -> list[int]: ...

    @staticmethod
    def equality_filter(
        query: WaveletTree | RankSelectBitVector | None,
        value: int | bool,
        /,
    ) -> list[int]:
        if isinstance(query, WaveletTree):
            target = int(value)
            CompressedQuerySupport.equality_count(
                query,
                target,
                0,
                len(query),
            )
            positions: list[int] = []
            for index in range(len(query)):
                if query.access(index) == target:
                    positions.append(index)
            return positions
        if isinstance(query, RankSelectBitVector):
            bit = bool(value)
            count = query.cardinality if bit else len(query) - query.cardinality
            positions = []
            for occurrence in range(1, count + 1):
                positions.append(query.select1(occurrence) if bit else query.select0(occurrence))
            return positions
        if query is None:
            if isinstance(value, bool):
                raise InvalidArgumentError("Bit vector must not be null.")
            raise InvalidArgumentError("Wavelet tree must not be null.")
        raise InvalidArgumentError("Unsupported equality filter target.")

    @staticmethod
    def range_count_ones(
        vector: RankSelectBitVector | None,
        left: int,
        right: int,
    ) -> int:
        if vector is None:
            raise InvalidArgumentError("Bit vector must not be null.")
        if left < 0 or right < left or right > len(vector):
            raise IndexOutOfBoundsError("Bit vector range is out of bounds.")
        return vector.rank1(right) - vector.rank1(left)

    @staticmethod
    def range_count_zeros(
        vector: RankSelectBitVector | None,
        left: int,
        right: int,
    ) -> int:
        if vector is None:
            raise InvalidArgumentError("Bit vector must not be null.")
        if left < 0 or right < left or right > len(vector):
            raise IndexOutOfBoundsError("Bit vector range is out of bounds.")
        return vector.rank0(right) - vector.rank0(left)

    @staticmethod
    def contains(bitmap: _BitmapLike | None, value: int) -> bool:
        if bitmap is None:
            raise InvalidArgumentError("Roaring bitmap must not be null.")
        return bitmap.contains(value)


__all__ = ["CompressedQuerySupport"]
