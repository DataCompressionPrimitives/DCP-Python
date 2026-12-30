"""Roaring bitmap over unsigned 32-bit integers with array and bitmap containers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_left
from collections.abc import Iterable, Iterator

from dcp.entities.bit import Bit, BitStreamCodecSupport, BitStreamSerializable
from dcp.entities.constants import BITS_IN_A_SHORT, BITS_IN_AN_INT, MASK_64
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream

_ARRAY_CONTAINER_THRESHOLD = 4096
_MASK_32 = 0xFFFFFFFF
_SIGNED_MAX = (1 << 31) - 1
_SIGNED_MIN = -(1 << 31)


def _signed_int32(value: int) -> int:
    masked = value & _MASK_32
    return masked - (1 << 32) if masked >= (1 << 31) else masked


def _split_value(value: int) -> tuple[int, int]:
    if value < _SIGNED_MIN or value > _MASK_32:
        raise InvalidArgumentError(f"Roaring bitmap value out of 32-bit range: {value}")
    raw = value & _MASK_32
    return raw >> 16, raw & 0xFFFF


class _Container(ABC):
    @abstractmethod
    def add(self, low_bits: int) -> _Container | None: ...

    @abstractmethod
    def remove(self, low_bits: int) -> _Container: ...

    @abstractmethod
    def contains(self, low_bits: int) -> bool: ...

    @abstractmethod
    def cardinality(self) -> int: ...

    @abstractmethod
    def is_empty(self) -> bool: ...

    @abstractmethod
    def to_lows(self) -> list[int]: ...

    @abstractmethod
    def clone(self) -> _Container: ...


class _ArrayContainer(_Container):
    __slots__ = ("_values",)

    def __init__(self, values: Iterable[int] | None = None) -> None:
        self._values = sorted(values) if values is not None else []

    def add(self, low_bits: int) -> _Container | None:
        position = bisect_left(self._values, low_bits)
        if position < len(self._values) and self._values[position] == low_bits:
            return None
        self._values.insert(position, low_bits)
        if len(self._values) > _ARRAY_CONTAINER_THRESHOLD:
            return _BitmapContainer.from_lows(self._values)
        return None

    def remove(self, low_bits: int) -> _Container:
        position = bisect_left(self._values, low_bits)
        if position < len(self._values) and self._values[position] == low_bits:
            del self._values[position]
        return self

    def contains(self, low_bits: int) -> bool:
        position = bisect_left(self._values, low_bits)
        return position < len(self._values) and self._values[position] == low_bits

    def cardinality(self) -> int:
        return len(self._values)

    def is_empty(self) -> bool:
        return not self._values

    def to_lows(self) -> list[int]:
        return list(self._values)

    def clone(self) -> _Container:
        return _ArrayContainer(self._values)


class _BitmapContainer(_Container):
    __slots__ = ("_words", "_cardinality")

    def __init__(self, words: list[int] | None = None, cardinality: int = 0) -> None:
        self._words = list(words) if words is not None else [0] * 1024
        self._cardinality = cardinality

    @classmethod
    def from_lows(cls, lows: Iterable[int]) -> _BitmapContainer:
        container = cls()
        for low_bits in lows:
            container.set_bit(low_bits)
        return container

    def set_bit(self, low_bits: int) -> None:
        word_index = low_bits >> 6
        mask = 1 << (low_bits & 63)
        if (self._words[word_index] & mask) == 0:
            self._words[word_index] |= mask
            self._cardinality += 1

    def add(self, low_bits: int) -> _Container | None:
        word_index = low_bits >> 6
        mask = 1 << (low_bits & 63)
        if (self._words[word_index] & mask) != 0:
            return None
        self._words[word_index] |= mask
        self._cardinality += 1
        return None

    def remove(self, low_bits: int) -> _Container:
        word_index = low_bits >> 6
        mask = 1 << (low_bits & 63)
        if (self._words[word_index] & mask) == 0:
            return self
        self._words[word_index] &= ~mask & MASK_64
        self._cardinality -= 1
        if self._cardinality <= _ARRAY_CONTAINER_THRESHOLD:
            return _ArrayContainer(self.to_lows())
        return self

    def contains(self, low_bits: int) -> bool:
        return (self._words[low_bits >> 6] & (1 << (low_bits & 63))) != 0

    def cardinality(self) -> int:
        return self._cardinality

    def is_empty(self) -> bool:
        return self._cardinality == 0

    def to_lows(self) -> list[int]:
        result: list[int] = []
        for word_index, word in enumerate(self._words):
            current = word
            while current != 0:
                lowest = current & -current
                bit = lowest.bit_length() - 1
                result.append((word_index << 6) + bit)
                current &= current - 1
        return result

    def clone(self) -> _Container:
        return _BitmapContainer(list(self._words), self._cardinality)


class RoaringBitmap(BitStreamSerializable):
    """A sorted set of 32-bit integers backed by array and bitmap containers."""

    ARRAY_CONTAINER_THRESHOLD = _ARRAY_CONTAINER_THRESHOLD

    def __init__(self, values: Iterable[int] | None = None) -> None:
        self._containers: dict[int, _Container] = {}
        if values is not None:
            for value in values:
                self.add(value)

    @classmethod
    def from_values(cls, values: Iterable[int]) -> RoaringBitmap:
        bitmap = cls()
        for value in values:
            bitmap.add(value)
        return bitmap

    def add(self, value: int) -> None:
        high_bits, low_bits = _split_value(value)
        self._add_raw((high_bits << 16) | low_bits)

    def _add_raw(self, raw_value: int) -> None:
        high_bits = raw_value >> 16
        low_bits = raw_value & 0xFFFF
        container = self._containers.get(high_bits)
        if container is None:
            created = _ArrayContainer()
            created.add(low_bits)
            self._containers[high_bits] = created
            return
        updated = container.add(low_bits)
        if updated is not None:
            self._containers[high_bits] = updated

    def remove(self, value: int) -> bool:
        high_bits, low_bits = _split_value(value)
        return self._remove_raw((high_bits << 16) | low_bits)

    def _remove_raw(self, raw_value: int) -> bool:
        high_bits = raw_value >> 16
        low_bits = raw_value & 0xFFFF
        container = self._containers.get(high_bits)
        if container is None or not container.contains(low_bits):
            return False
        updated = container.remove(low_bits)
        if updated.is_empty():
            del self._containers[high_bits]
        elif updated is not container:
            self._containers[high_bits] = updated
        return True

    def discard(self, value: int) -> None:
        self.remove(value)

    def contains(self, value: int) -> bool:
        high_bits, low_bits = _split_value(value)
        return self._contains_raw((high_bits << 16) | low_bits)

    def _contains_raw(self, raw_value: int) -> bool:
        high_bits = raw_value >> 16
        low_bits = raw_value & 0xFFFF
        container = self._containers.get(high_bits)
        return container is not None and container.contains(low_bits)

    def cardinality(self) -> int:
        return sum(container.cardinality() for container in self._containers.values())

    def is_empty(self) -> bool:
        return not self._containers

    def clear(self) -> None:
        self._containers.clear()

    def to_array(self) -> list[int]:
        result: list[int] = []
        for raw_value in self._raw_values():
            result.append(_signed_int32(raw_value))
        return result

    def to_list(self) -> list[int]:
        return self.to_array()

    def _raw_values(self) -> list[int]:
        result: list[int] = []
        for high_bits in sorted(self._containers):
            container = self._containers[high_bits]
            for low_bits in container.to_lows():
                result.append((high_bits << 16) | low_bits)
        return result

    def copy(self) -> RoaringBitmap:
        result = RoaringBitmap()
        for high_bits, container in self._containers.items():
            result._containers[high_bits] = container.clone()
        return result

    clone = copy

    def or_(self, other: RoaringBitmap | None) -> None:
        other_bitmap = self._require_other(other)
        for raw_value in other_bitmap._raw_values():
            self._add_raw(raw_value)

    def and_(self, other: RoaringBitmap | None) -> None:
        other_bitmap = self._require_other(other)
        replacements: list[tuple[int, _Container | None]] = []
        for high_bits, container in self._containers.items():
            intersection = [
                low_bits for low_bits in container.to_lows() if other_bitmap._contains_raw((high_bits << 16) | low_bits)
            ]
            if not intersection:
                replacements.append((high_bits, None))
            elif len(intersection) > _ARRAY_CONTAINER_THRESHOLD:
                replacements.append((high_bits, _BitmapContainer.from_lows(intersection)))
            else:
                replacements.append((high_bits, _ArrayContainer(intersection)))
        for high_bits, replacement in replacements:
            if replacement is None:
                del self._containers[high_bits]
            else:
                self._containers[high_bits] = replacement

    def xor(self, other: RoaringBitmap | None) -> None:
        other_bitmap = self._require_other(other)
        for raw_value in other_bitmap._raw_values():
            if self._contains_raw(raw_value):
                self._remove_raw(raw_value)
            else:
                self._add_raw(raw_value)

    def update(self, *others: RoaringBitmap) -> None:
        for other in others:
            self.or_(other)

    def intersection_update(self, *others: RoaringBitmap) -> None:
        for other in others:
            self.and_(other)

    def symmetric_difference_update(self, other: RoaringBitmap) -> None:
        self.xor(other)

    def union(self, *others: RoaringBitmap) -> RoaringBitmap:
        result = self.copy()
        for other in others:
            result.or_(other)
        return result

    def intersection(self, *others: RoaringBitmap) -> RoaringBitmap:
        result = self.copy()
        for other in others:
            result.and_(other)
        return result

    def difference(self, *others: RoaringBitmap) -> RoaringBitmap:
        result = self.copy()
        for other in others:
            other_bitmap = self._require_other(other)
            for raw_value in other_bitmap._raw_values():
                result._remove_raw(raw_value)
        return result

    def symmetric_difference(self, other: RoaringBitmap) -> RoaringBitmap:
        result = self.copy()
        result.xor(other)
        return result

    @staticmethod
    def _require_other(other: RoaringBitmap | None) -> RoaringBitmap:
        if other is None:
            raise InvalidArgumentError("Other bitmap must not be null.")
        return other

    def __or__(self, other: object) -> RoaringBitmap:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        return self.union(other)

    def __and__(self, other: object) -> RoaringBitmap:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        return self.intersection(other)

    def __xor__(self, other: object) -> RoaringBitmap:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        return self.symmetric_difference(other)

    def __ior__(self, other: object) -> RoaringBitmap:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        self.or_(other)
        return self

    def __iand__(self, other: object) -> RoaringBitmap:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        self.and_(other)
        return self

    def __ixor__(self, other: object) -> RoaringBitmap:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        self.xor(other)
        return self

    def __iter__(self) -> Iterator[int]:
        return iter(self.to_array())

    def __len__(self) -> int:
        return self.cardinality()

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, int):
            return False
        return self.contains(value)

    def __bool__(self) -> bool:
        return not self.is_empty()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        return self._raw_values() == other._raw_values()

    def __repr__(self) -> str:
        return f"RoaringBitmap({self.to_array()!r})"

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        BitStreamCodecSupport.write_unsigned(bit_output_stream, len(self._containers), BITS_IN_AN_INT)
        for high_bits in sorted(self._containers):
            container = self._containers[high_bits]
            BitStreamCodecSupport.write_unsigned(bit_output_stream, high_bits, BITS_IN_A_SHORT)
            if isinstance(container, _BitmapContainer):
                bit_output_stream.write_bit(Bit.TRUE)
                BitStreamCodecSupport.write_unsigned(bit_output_stream, container.cardinality(), BITS_IN_AN_INT)
                for word in container._words:
                    BitStreamCodecSupport.write_unsigned(bit_output_stream, word & MASK_64, 64)
            else:
                bit_output_stream.write_bit(Bit.FALSE)
                values = container.to_lows()
                BitStreamCodecSupport.write_unsigned(bit_output_stream, len(values), BITS_IN_AN_INT)
                for value in values:
                    BitStreamCodecSupport.write_unsigned(bit_output_stream, value, BITS_IN_A_SHORT)

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream | None) -> RoaringBitmap:
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        try:
            container_count = BitStreamCodecSupport.read_unsigned(bit_input_stream, BITS_IN_AN_INT)
            if container_count < 0 or container_count > 65536:
                raise InvalidArgumentError(f"Container count out of range. Count: {container_count}")
            bitmap = cls()
            for _ in range(container_count):
                key = BitStreamCodecSupport.read_unsigned(bit_input_stream, BITS_IN_A_SHORT)
                is_bitmap = bool(bit_input_stream.read_bit())
                if not is_bitmap:
                    cardinality = BitStreamCodecSupport.read_unsigned(bit_input_stream, BITS_IN_AN_INT)
                    if cardinality < 0 or cardinality > _ARRAY_CONTAINER_THRESHOLD:
                        raise InvalidArgumentError(f"Array container cardinality out of range. {cardinality}")
                    container: _Container = _ArrayContainer()
                    for _ in range(cardinality):
                        value = BitStreamCodecSupport.read_unsigned(bit_input_stream, BITS_IN_A_SHORT)
                        updated = container.add(value)
                        if updated is not None:
                            container = updated
                    if not container.is_empty():
                        bitmap._containers[key] = container
                else:
                    cardinality = BitStreamCodecSupport.read_unsigned(bit_input_stream, BITS_IN_AN_INT)
                    if cardinality < 0 or cardinality > 65536:
                        raise InvalidArgumentError(f"Bitmap container cardinality out of range. {cardinality}")
                    words = [
                        BitStreamCodecSupport.read_fixed_width(bit_input_stream, 64) & MASK_64 for _ in range(1024)
                    ]
                    bitmap_container = _BitmapContainer(words, cardinality)
                    if cardinality > 0:
                        bitmap._containers[key] = bitmap_container
            return bitmap
        except InvalidArgumentError:
            raise
        except (InvalidStateError, IndexOutOfBoundsError) as exc:
            raise InvalidArgumentError("Encoded Roaring bitmap truncated.") from exc


setattr(RoaringBitmap, "or", RoaringBitmap.or_)
setattr(RoaringBitmap, "and", RoaringBitmap.and_)
