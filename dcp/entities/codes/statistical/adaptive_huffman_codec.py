"""Adaptive canonical Huffman codec without a transmitted table."""

from __future__ import annotations

from typing import List, Optional

from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.codes.statistical.canonical_huffman import CanonicalHuffman
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_SYMBOL_COUNT = 256


def _initial_weights() -> List[int]:
    return [1] * _SYMBOL_COUNT


def _symbols() -> List[int]:
    return list(range(_SYMBOL_COUNT))


class AdaptiveHuffmanCodec(ByteCodec):
    """Symbol-adaptive canonical Huffman codec with uniform initial frequencies."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Adaptive Huffman length hint must be non-negative.")
        weights = _initial_weights()
        symbols = _symbols()
        for _ in range(hint):
            symbol = input_stream.read_byte() & 0xFF
            table = CanonicalHuffman.build(symbols, weights, CanonicalHuffman.MAXIMUM_CODE_BITS)
            table.write_symbol(output, symbol)
            weights[symbol] += 1

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Adaptive Huffman length hint must be non-negative.")
        weights = _initial_weights()
        symbols = _symbols()
        for _ in range(hint):
            table = CanonicalHuffman.build(symbols, weights, CanonicalHuffman.MAXIMUM_CODE_BITS)
            symbol = table.read_symbol(input_stream)
            output.write_byte(symbol)
            weights[symbol] += 1


__all__ = ["AdaptiveHuffmanCodec"]
