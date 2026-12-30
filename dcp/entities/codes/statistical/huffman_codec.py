"""Tree-serialized Huffman codec for byte arrays."""

from __future__ import annotations

from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.codes.statistical.prefix_codec_support import (
    PrefixCodecSupport,
    PrefixNode,
    build_tree_from_frequencies,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class HuffmanCodec(ByteCodec, BufferingBitStreamCodec):
    """Huffman coding codec with a serialized prefix tree."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "HuffmanCodec")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input, length)
        PrefixCodecSupport.encode_payload(output, data, build_tree(data))

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("HuffmanCodec length hint must be non-negative.")
        PrefixCodecSupport.decode_payload(input, output, hint)


def build_tree(data: bytes) -> Optional[PrefixNode]:
    frequencies: List[int] = [0] * 256
    for value in data:
        frequencies[value & 0xFF] += 1
    return build_tree_from_frequencies(tuple(frequencies))


__all__ = ["HuffmanCodec"]
