"""Canonical Huffman code construction and lookup tables."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from dcp.entities.bit import Bit
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream


class _Node:
    __slots__ = ("symbol", "zero", "one")

    def __init__(self) -> None:
        self.symbol = -1
        self.zero: Optional[_Node] = None
        self.one: Optional[_Node] = None

    @property
    def is_leaf(self) -> bool:
        return self.symbol >= 0


@dataclass(frozen=True)
class _TreeNode:
    weight: int
    minimum_symbol: int
    node: _Node
    zero: Optional[_TreeNode]
    one: Optional[_TreeNode]


class CanonicalHuffman:
    """Shared canonical Huffman code builder."""

    MAXIMUM_CODE_BITS = 62

    class Table:
        """Immutable canonical code table."""

        __slots__ = (
            "_symbols",
            "_lengths",
            "_codes",
            "_index_by_symbol",
            "_root",
            "_maximum_length",
        )

        def __init__(
            self,
            symbols: Tuple[int, ...],
            lengths: Tuple[int, ...],
            codes: Tuple[int, ...],
            root: _Node,
            maximum_length: int,
        ) -> None:
            self._symbols = symbols
            self._lengths = lengths
            self._codes = codes
            self._index_by_symbol: Dict[int, int] = {symbol: index for index, symbol in enumerate(symbols)}
            self._root = root
            self._maximum_length = maximum_length

        @property
        def symbol_count(self) -> int:
            return len(self._symbols)

        def __len__(self) -> int:
            return len(self._symbols)

        @property
        def symbols(self) -> Tuple[int, ...]:
            return self._symbols

        @property
        def lengths(self) -> Tuple[int, ...]:
            return self._lengths

        @property
        def codes(self) -> Tuple[int, ...]:
            return self._codes

        def symbol_at(self, index: int) -> int:
            return self._symbols[index]

        def length_at(self, index: int) -> int:
            return self._lengths[index]

        def code_length(self, symbol: int) -> int:
            index = self._index_by_symbol.get(symbol)
            if index is None:
                raise InvalidArgumentError(f"Unknown Huffman symbol: {symbol}")
            return self._lengths[index]

        @property
        def maximum_length(self) -> int:
            return self._maximum_length

        def write_symbol(self, output: BitOutputStream, symbol: int) -> None:
            index = self._index_by_symbol.get(symbol)
            if index is None:
                raise InvalidArgumentError(f"Unknown Huffman symbol: {symbol}")
            length = self._lengths[index]
            code = self._codes[index]
            for bit in range(length - 1, -1, -1):
                output.write_bit(Bit.TRUE if ((code >> bit) & 1) != 0 else Bit.FALSE)

        def read_symbol(self, input_stream: BitInputStream) -> int:
            node = self._root
            while not node.is_leaf:
                next_node = node.one if bool(input_stream.read_bit()) else node.zero
                if next_node is None:
                    raise InvalidArgumentError("Invalid canonical Huffman code in stream.")
                node = next_node
            return node.symbol

    @classmethod
    def build(
        cls,
        symbols: Sequence[int],
        weights: Sequence[int],
        maximum_code_bits: int = MAXIMUM_CODE_BITS,
    ) -> CanonicalHuffman.Table:
        if symbols is None or weights is None or len(symbols) == 0 or len(symbols) != len(weights):
            raise InvalidArgumentError("Huffman symbols and weights must be non-empty and equal.")
        if maximum_code_bits < 1 or maximum_code_bits > cls.MAXIMUM_CODE_BITS:
            raise InvalidArgumentError("Invalid maximum Huffman code length.")
        position_by_symbol: Dict[int, int] = {}
        queue: List[Tuple[int, int, int, _TreeNode]] = []
        counter = 0
        for index in range(len(symbols)):
            symbol = symbols[index]
            weight = weights[index]
            if weight <= 0:
                raise InvalidArgumentError("Huffman symbol weights must be positive.")
            if symbol in position_by_symbol:
                raise InvalidArgumentError(f"Duplicate Huffman symbol: {symbol}")
            position_by_symbol[symbol] = index
            leaf = _Node()
            leaf.symbol = symbol
            heapq.heappush(
                queue,
                (weight, symbol, counter, _TreeNode(weight, symbol, leaf, None, None)),
            )
            counter += 1
        while len(queue) > 1:
            zero = heapq.heappop(queue)[3]
            one = heapq.heappop(queue)[3]
            parent = _Node()
            parent.zero = zero.node
            parent.one = one.node
            weight = zero.weight + one.weight
            minimum_symbol = min(zero.minimum_symbol, one.minimum_symbol)
            heapq.heappush(
                queue,
                (
                    weight,
                    minimum_symbol,
                    counter,
                    _TreeNode(weight, minimum_symbol, parent, zero, one),
                ),
            )
            counter += 1
        lengths = [0] * len(symbols)
        cls._assign_lengths(queue[0][3], 0, lengths, position_by_symbol)
        for length in lengths:
            if length < 1 or length > maximum_code_bits:
                raise InvalidArgumentError(f"Huffman code length out of range: {length}")
        order = list(range(len(symbols)))
        order.sort(key=lambda index: (lengths[index], symbols[index]))
        sorted_symbols = tuple(symbols[index] for index in order)
        sorted_lengths = tuple(lengths[index] for index in order)
        return cls._build_from_lengths(sorted_symbols, sorted_lengths, maximum_code_bits)

    @classmethod
    def from_code_lengths(cls, symbols: Sequence[int], lengths: Sequence[int]) -> CanonicalHuffman.Table:
        if symbols is None or lengths is None or len(symbols) == 0 or len(symbols) != len(lengths):
            raise InvalidArgumentError("Huffman symbols and lengths must be non-empty and equal.")
        order = list(range(len(symbols)))
        order.sort(key=lambda index: (lengths[index], symbols[index]))
        sorted_symbols: List[int] = []
        sorted_lengths: List[int] = []
        for original in order:
            length = lengths[original]
            if length < 1 or length > cls.MAXIMUM_CODE_BITS:
                raise InvalidArgumentError(f"Invalid Huffman code length: {length}")
            sorted_symbols.append(symbols[original])
            sorted_lengths.append(length)
        return cls._build_from_lengths(tuple(sorted_symbols), tuple(sorted_lengths), cls.MAXIMUM_CODE_BITS)

    @classmethod
    def _build_from_lengths(
        cls,
        symbols: Tuple[int, ...],
        lengths: Tuple[int, ...],
        maximum_code_bits: int,
    ) -> CanonicalHuffman.Table:
        codes: List[int] = []
        next_code = 0
        previous_length = 0
        maximum_length = 1
        for index in range(len(symbols)):
            length = lengths[index]
            if length < 1 or length > maximum_code_bits:
                raise InvalidArgumentError(f"Huffman code length out of range: {length}")
            next_code <<= length - previous_length
            codes.append(next_code)
            if length < cls.MAXIMUM_CODE_BITS and next_code >= (1 << length):
                raise InvalidArgumentError("Canonical Huffman table overflows.")
            next_code += 1
            previous_length = length
            maximum_length = max(maximum_length, length)
        root = _Node()
        for index in range(len(symbols)):
            node = root
            code = codes[index]
            length = lengths[index]
            for bit in range(length - 1, -1, -1):
                if node.is_leaf:
                    raise InvalidArgumentError("Huffman table has a prefix conflict.")
                one = ((code >> bit) & 1) != 0
                if one:
                    if node.one is None:
                        node.one = _Node()
                    node = node.one
                else:
                    if node.zero is None:
                        node.zero = _Node()
                    node = node.zero
            if node.is_leaf or node.zero is not None or node.one is not None:
                raise InvalidArgumentError("Huffman table has duplicate codes.")
            node.symbol = symbols[index]
        return cls.Table(symbols, lengths, tuple(codes), root, maximum_length)

    @classmethod
    def _assign_lengths(
        cls,
        node: Optional[_TreeNode],
        depth: int,
        lengths: List[int],
        position_by_symbol: Dict[int, int],
    ) -> None:
        if node is None:
            return
        if node.node.is_leaf:
            position = position_by_symbol.get(node.node.symbol)
            if position is None:
                raise InvalidStateError("Missing Huffman symbol position.")
            lengths[position] = max(1, depth)
            return
        cls._assign_lengths(node.zero, depth + 1, lengths, position_by_symbol)
        cls._assign_lengths(node.one, depth + 1, lengths, position_by_symbol)


__all__ = ["CanonicalHuffman"]
