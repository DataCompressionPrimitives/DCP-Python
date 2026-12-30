"""Shannon-Fano codec for byte arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.codes.statistical.prefix_codec_support import (
    PrefixCodecSupport,
    PrefixNode,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


@dataclass(frozen=True)
class _SymbolFrequency:
    symbol: int
    frequency: int


class ShannonFanoCodec(ByteCodec, BufferingBitStreamCodec):
    """Shannon-Fano coding codec sharing the prefix-tree payload format."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "ShannonFanoCodec")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input, length)
        PrefixCodecSupport.encode_payload(output, data, _build_tree(data))

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("ShannonFanoCodec length hint must be non-negative.")
        PrefixCodecSupport.decode_payload(input, output, hint)


def _build_tree(data: bytes) -> PrefixNode:
    frequencies: List[int] = [0] * 256
    for value in data:
        frequencies[value & 0xFF] += 1
    symbols = [_SymbolFrequency(symbol, frequencies[symbol]) for symbol in range(256) if frequencies[symbol] > 0]
    symbols.sort(key=lambda entry: (-entry.frequency, entry.symbol))
    return _build_subtree(symbols, 0, len(symbols))


def _build_subtree(symbols: List[_SymbolFrequency], start_index: int, end_index: int) -> PrefixNode:
    if end_index - start_index == 1:
        entry = symbols[start_index]
        return PrefixNode.leaf(entry.symbol, entry.frequency)
    total_frequency = 0
    for index in range(start_index, end_index):
        total_frequency += symbols[index].frequency
    cumulative_frequency = 0
    best_difference = (1 << 63) - 1
    best_split = start_index + 1
    for split_index in range(start_index + 1, end_index):
        cumulative_frequency += symbols[split_index - 1].frequency
        difference = abs(total_frequency - 2 * cumulative_frequency)
        if difference < best_difference:
            best_difference = difference
            best_split = split_index
    left = _build_subtree(symbols, start_index, best_split)
    right = _build_subtree(symbols, best_split, end_index)
    return PrefixNode.internal(left, right)


__all__ = ["ShannonFanoCodec"]
