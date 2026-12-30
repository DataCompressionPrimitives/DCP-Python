"""Burrows-Wheeler Transform codec and inverse rotation sorting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_SYMBOL_COUNT = 256


@dataclass(frozen=True)
class BwtResult:
    """Result of a forward Burrows-Wheeler transform."""

    last_column: bytes
    primary_index: int


BurrowsWheelerResult = BwtResult


class BurrowsWheelerCodec(ByteCodec, BufferingBitStreamCodec):
    """BWT codec using regular cyclic rotations."""

    Result = BwtResult

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "BWT")
        data = BitStreamCodecSupport.read_bytes(input_stream, length)
        result = self.forward(data)
        BitStreamCodecSupport.write_unsigned(output, result.primary_index, 32)
        BitStreamCodecSupport.write_bytes(output, result.last_column)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "BWT")
        primary_index = BitStreamCodecSupport.read_unsigned(input_stream, 32)
        last_column = BitStreamCodecSupport.read_bytes(input_stream, length)
        decoded = self.inverse(last_column, int(primary_index))
        BitStreamCodecSupport.write_bytes(output, decoded)

    @staticmethod
    def forward(data: bytes) -> BwtResult:
        if data is None:
            raise InvalidArgumentError("Input must not be null.")
        raw = bytes(data)
        length = len(raw)
        if length == 0:
            return BwtResult(b"", 0)
        order = _sorted_rotation_starts(raw)
        last_column = bytearray(length)
        primary_index = 0
        for row in range(length):
            start = order[row]
            last_column[row] = raw[(start + length - 1) % length]
            if start == 0:
                primary_index = row
        return BwtResult(bytes(last_column), primary_index)

    @staticmethod
    def inverse(last_column: bytes, primary_index: int) -> bytes:
        if last_column is None:
            raise InvalidArgumentError("Last column must not be null.")
        raw = bytes(last_column)
        length = len(raw)
        if length == 0:
            return b""
        if primary_index < 0 or primary_index >= length:
            raise InvalidArgumentError(f"Primary index out of range. Index: {primary_index} Length: {length}")
        counts = [0] * _SYMBOL_COUNT
        for symbol in raw:
            counts[symbol & 0xFF] += 1
        starts = [0] * _SYMBOL_COUNT
        cumulative = 0
        for symbol in range(_SYMBOL_COUNT):
            starts[symbol] = cumulative
            cumulative += counts[symbol]
        next_row = [0] * length
        occurrences = [0] * _SYMBOL_COUNT
        for row in range(length):
            symbol = raw[row] & 0xFF
            next_row[row] = starts[symbol] + occurrences[symbol]
            occurrences[symbol] += 1
        result = bytearray(length)
        row = primary_index
        for position in range(length - 1, -1, -1):
            result[position] = raw[row]
            row = next_row[row]
        return bytes(result)


def _sorted_rotation_starts(data: bytes) -> List[int]:
    length = len(data)
    order = [0] * length
    classes = [0] * length
    counts = [0] * max(_SYMBOL_COUNT, length)
    for symbol in data:
        counts[symbol & 0xFF] += 1
    for symbol in range(1, _SYMBOL_COUNT):
        counts[symbol] += counts[symbol - 1]
    for index in range(length - 1, -1, -1):
        symbol = data[index] & 0xFF
        counts[symbol] -= 1
        order[counts[symbol]] = index
    class_count = 1
    classes[order[0]] = 0
    for index in range(1, length):
        if (data[order[index]] & 0xFF) != (data[order[index - 1]] & 0xFF):
            class_count += 1
        classes[order[index]] = class_count - 1
    shift = 1
    while shift < length and class_count < length:
        new_order = [0] * length
        for index in range(length):
            shifted = order[index] - shift
            if shifted < 0:
                shifted += length
            new_order[index] = shifted
        class_counts = [0] * class_count
        for index in range(length):
            class_counts[classes[new_order[index]]] += 1
        for index in range(1, class_count):
            class_counts[index] += class_counts[index - 1]
        for index in range(length - 1, -1, -1):
            start = new_order[index]
            clazz = classes[start]
            class_counts[clazz] -= 1
            order[class_counts[clazz]] = start
        new_classes = [0] * length
        new_class_count = 1
        new_classes[order[0]] = 0
        for index in range(1, length):
            current = order[index]
            previous = order[index - 1]
            current_pair1 = classes[current]
            current_pair2 = classes[(current + shift) % length]
            previous_pair1 = classes[previous]
            previous_pair2 = classes[(previous + shift) % length]
            if current_pair1 != previous_pair1 or current_pair2 != previous_pair2:
                new_class_count += 1
            new_classes[current] = new_class_count - 1
        classes = new_classes
        class_count = new_class_count
        shift <<= 1
    return order


__all__ = ["BwtResult", "BurrowsWheelerCodec", "BurrowsWheelerResult"]
