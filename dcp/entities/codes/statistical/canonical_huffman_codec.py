"""Explicit canonical Huffman codec for byte streams."""

from __future__ import annotations

from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.codes.statistical.canonical_huffman import CanonicalHuffman
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class CanonicalHuffmanCodec(ByteCodec, BufferingBitStreamCodec):
    """Canonical Huffman codec serializing only symbols and code lengths."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Canonical Huffman")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input, length)
        frequencies: List[int] = [0] * 256
        for value in data:
            frequencies[value & 0xFF] += 1
        symbols: List[int] = []
        weights: List[int] = []
        for symbol in range(256):
            if frequencies[symbol] > 0:
                symbols.append(symbol)
                weights.append(frequencies[symbol])
        table = CanonicalHuffman.build(symbols, weights, CanonicalHuffman.MAXIMUM_CODE_BITS)
        BitStreamCodecSupport.write_unsigned(output, table.symbol_count, 32)
        for entry in range(table.symbol_count):
            BitStreamCodecSupport.write_unsigned(output, table.symbol_at(entry), 8)
            BitStreamCodecSupport.write_unsigned(output, table.length_at(entry), 16)
        for value in data:
            table.write_symbol(output, value & 0xFF)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Canonical Huffman length hint must be non-negative.")
        if hint == 0:
            return
        symbol_count_long = BitStreamCodecSupport.read_unsigned(input_stream, 32)
        if symbol_count_long < 1 or symbol_count_long > 256:
            raise InvalidArgumentError(f"Canonical Huffman symbol count out of range: {symbol_count_long}")
        symbol_count = int(symbol_count_long)
        symbols: List[int] = []
        lengths: List[int] = []
        for _ in range(symbol_count):
            symbols.append(BitStreamCodecSupport.read_unsigned(input_stream, 8))
            lengths.append(BitStreamCodecSupport.read_unsigned(input_stream, 16))
        table = CanonicalHuffman.from_code_lengths(symbols, lengths)
        for _ in range(hint):
            output.write_byte(table.read_symbol(input_stream))


__all__ = ["CanonicalHuffmanCodec"]
