"""Shared prefix-tree payload encoder and decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from dcp.entities.bit import Bit, BitStreamCodecSupport
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

MAXIMUM_TREE_DEPTH = 256


@dataclass(frozen=True)
class PrefixNode:
    """A node in a prefix code tree."""

    symbol: int
    weight: int
    min_symbol: int
    left: Optional[PrefixNode] = None
    right: Optional[PrefixNode] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    @classmethod
    def leaf(cls, symbol: int, weight: int) -> PrefixNode:
        return cls(symbol=symbol, weight=weight, min_symbol=symbol)

    @classmethod
    def internal(cls, left: PrefixNode, right: PrefixNode) -> PrefixNode:
        return cls(
            symbol=-1,
            weight=left.weight + right.weight,
            min_symbol=min(left.min_symbol, right.min_symbol),
            left=left,
            right=right,
        )


Node = PrefixNode


class PrefixCodecSupport:
    """Tree-serialized prefix code payload helpers."""

    Node = PrefixNode
    MAXIMUM_TREE_DEPTH = MAXIMUM_TREE_DEPTH

    @staticmethod
    def encode_payload(output: BitOutputStream, data: bytes, root: Optional[PrefixNode]) -> None:
        if len(data) == 0:
            return
        if root is None:
            raise InvalidArgumentError("Tree must not be null for non-empty input.")
        PrefixCodecSupport._write_tree(output, root, 0)
        code_paths = PrefixCodecSupport._build_code_paths(root)
        for value in data:
            symbol = value & 0xFF
            code_path = code_paths[symbol]
            if code_path is None:
                raise InvalidArgumentError(f"Symbol not present in code table. Symbol: {symbol}")
            for character in code_path:
                output.write_bit(Bit.TRUE if character == "1" else Bit.FALSE)

    @staticmethod
    def decode_payload(input_stream: BitInputStream, output: BitOutputStream, length: int) -> None:
        if length == 0:
            return
        root = PrefixCodecSupport._read_tree(input_stream, 0)
        for _ in range(length):
            output.write_byte(PrefixCodecSupport._decode_symbol(input_stream, root))

    @staticmethod
    def _write_tree(output: BitOutputStream, node: PrefixNode, depth: int) -> None:
        if depth > MAXIMUM_TREE_DEPTH:
            raise InvalidArgumentError("Prefix tree is too deep.")
        if node.is_leaf:
            output.write_bit(Bit.FALSE)
            BitStreamCodecSupport.write_unsigned(output, node.symbol, 8)
            return
        if node.left is None or node.right is None:
            raise InvalidArgumentError("Malformed prefix tree.")
        output.write_bit(Bit.TRUE)
        PrefixCodecSupport._write_tree(output, node.left, depth + 1)
        PrefixCodecSupport._write_tree(output, node.right, depth + 1)

    @staticmethod
    def _read_tree(input_stream: BitInputStream, depth: int) -> PrefixNode:
        if depth > MAXIMUM_TREE_DEPTH:
            raise InvalidArgumentError("Prefix tree is too deep.")
        is_internal = bool(input_stream.read_bit())
        if not is_internal:
            symbol = BitStreamCodecSupport.read_unsigned(input_stream, 8)
            return PrefixNode.leaf(symbol, 0)
        left = PrefixCodecSupport._read_tree(input_stream, depth + 1)
        right = PrefixCodecSupport._read_tree(input_stream, depth + 1)
        return PrefixNode.internal(left, right)

    @staticmethod
    def _build_code_paths(root: PrefixNode) -> List[Optional[str]]:
        code_paths: List[Optional[str]] = [None] * 256
        PrefixCodecSupport._fill_code_paths(root, "", code_paths)
        return code_paths

    @staticmethod
    def _fill_code_paths(node: PrefixNode, prefix: str, code_paths: List[Optional[str]]) -> None:
        if node.is_leaf:
            if node.symbol < 0 or node.symbol > 255:
                raise InvalidArgumentError(f"Symbol out of range. Symbol: {node.symbol}")
            code_paths[node.symbol] = prefix
            return
        if node.left is None or node.right is None:
            raise InvalidArgumentError("Malformed prefix tree.")
        PrefixCodecSupport._fill_code_paths(node.left, prefix + "0", code_paths)
        PrefixCodecSupport._fill_code_paths(node.right, prefix + "1", code_paths)

    @staticmethod
    def _decode_symbol(input_stream: BitInputStream, root: PrefixNode) -> int:
        node = root
        while not node.is_leaf:
            next_node = node.right if bool(input_stream.read_bit()) else node.left
            if next_node is None:
                raise InvalidArgumentError("Invalid prefix code in stream.")
            node = next_node
        return node.symbol


def build_tree_from_frequencies(frequencies: Tuple[int, ...]) -> Optional[PrefixNode]:
    """Build a Huffman tree by weight then minimum symbol."""

    import heapq

    queue: List[Tuple[int, int, int, PrefixNode]] = []
    counter = 0
    for symbol, weight in enumerate(frequencies):
        if weight > 0:
            heapq.heappush(queue, (weight, symbol, counter, PrefixNode.leaf(symbol, weight)))
            counter += 1
    while len(queue) > 1:
        first = heapq.heappop(queue)[3]
        second = heapq.heappop(queue)[3]
        parent = PrefixNode.internal(first, second)
        heapq.heappush(queue, (parent.weight, parent.min_symbol, counter, parent))
        counter += 1
    return queue[0][3] if queue else None


__all__ = [
    "MAXIMUM_TREE_DEPTH",
    "Node",
    "PrefixCodecSupport",
    "PrefixNode",
    "build_tree_from_frequencies",
]
