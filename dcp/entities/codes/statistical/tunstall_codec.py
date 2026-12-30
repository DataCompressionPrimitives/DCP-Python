"""Tunstall variable-to-fixed phrase codec for byte arrays."""

from __future__ import annotations

import heapq
from typing import List, Optional, Tuple

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_PADDING_SYMBOL = 0
_MAXIMUM_TREE_DEPTH = 1024


class _TunstallNode:
    __slots__ = ("symbol", "children", "probability", "sequence", "code_index")

    def __init__(
        self,
        symbol: int,
        children: Optional[List[_TunstallNode]],
        probability: float,
        sequence: int,
    ) -> None:
        self.symbol = symbol
        self.children = children
        self.probability = probability
        self.sequence = sequence
        self.code_index = -1

    @property
    def is_leaf(self) -> bool:
        return self.children is None


class TunstallCodec(ByteCodec, BufferingBitStreamCodec):
    """Tunstall phrase codec with fixed-width codewords."""

    def __init__(self, code_bits: int = 8) -> None:
        if code_bits < 1 or code_bits > 16:
            raise InvalidArgumentError(f"Code width must be in range 1-16. Width: {code_bits}")
        self._code_bits = code_bits

    @property
    def code_bits(self) -> int:
        return self._code_bits

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Tunstall")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input_stream, length)
        frequencies: List[int] = [0] * 256
        for value in data:
            frequencies[value & 0xFF] += 1
        if frequencies[_PADDING_SYMBOL] == 0:
            frequencies[_PADDING_SYMBOL] = 1
        alphabet: List[int] = [symbol for symbol in range(256) if frequencies[symbol] > 0]
        alphabet_size = len(alphabet)
        total_frequency = sum(frequencies[symbol] for symbol in alphabet)
        maximum_leaves = 1 << self._code_bits
        if alphabet_size > maximum_leaves:
            raise InvalidArgumentError(
                f"Alphabet size {alphabet_size} exceeds codeword capacity {maximum_leaves}. codeBits: {self._code_bits}"
            )
        symbol_probabilities = [frequencies[alphabet[index]] / total_frequency for index in range(alphabet_size)]

        sequence = 0
        root_children: List[_TunstallNode] = []
        leaf_queue: List[Tuple[float, int, _TunstallNode]] = []
        for index in range(alphabet_size):
            leaf = _TunstallNode(alphabet[index], None, symbol_probabilities[index], sequence)
            sequence += 1
            root_children.append(leaf)
            heapq.heappush(leaf_queue, (-leaf.probability, leaf.sequence, leaf))
        root = _TunstallNode(-1, root_children, 1.0, sequence)
        sequence += 1
        leaf_count = alphabet_size
        while alphabet_size > 1 and leaf_queue:
            best_leaf = leaf_queue[0][2]
            if best_leaf.probability <= 0.0:
                break
            if leaf_count + (alphabet_size - 1) > maximum_leaves:
                break
            heapq.heappop(leaf_queue)
            new_children: List[_TunstallNode] = []
            base_probability = best_leaf.probability
            for index in range(alphabet_size):
                expanded_child = _TunstallNode(
                    alphabet[index],
                    None,
                    base_probability * symbol_probabilities[index],
                    sequence,
                )
                sequence += 1
                new_children.append(expanded_child)
                heapq.heappush(leaf_queue, (-expanded_child.probability, expanded_child.sequence, expanded_child))
            expanded = _TunstallNode(-1, new_children, best_leaf.probability, best_leaf.sequence)
            _replace_child(root, best_leaf, expanded)
            leaf_count += alphabet_size - 1

        leaves: List[_TunstallNode] = []
        _assign_codes(root, leaves)

        BitStreamCodecSupport.write_unsigned(output, self._code_bits, 8)
        BitStreamCodecSupport.write_unsigned(output, alphabet_size, 16)
        for symbol in alphabet:
            BitStreamCodecSupport.write_unsigned(output, symbol, 8)
        _write_tree(output, root)

        current_node = root
        for value in data:
            symbol = value & 0xFF
            child = _find_child(current_node, symbol, alphabet)
            if child is None:
                raise InvalidArgumentError(f"Symbol cannot be encoded by Tunstall tree. Symbol: {symbol}")
            current_node = child
            if current_node.is_leaf:
                BitStreamCodecSupport.write_unsigned(output, current_node.code_index, self._code_bits)
                current_node = root
        if current_node is not root:
            while not current_node.is_leaf:
                padded_child = _find_child(current_node, _PADDING_SYMBOL, alphabet)
                if padded_child is None:
                    raise InvalidArgumentError("Unable to pad partial Tunstall phrase.")
                current_node = padded_child
            BitStreamCodecSupport.write_unsigned(output, current_node.code_index, self._code_bits)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Tunstall length hint must be non-negative.")
        if hint == 0:
            return
        stream_code_bits = BitStreamCodecSupport.read_unsigned(input_stream, 8)
        if stream_code_bits < 1 or stream_code_bits > 16:
            raise InvalidArgumentError(f"Code width out of range. Width: {stream_code_bits}")
        alphabet_size = BitStreamCodecSupport.read_unsigned(input_stream, 16)
        if alphabet_size < 1 or alphabet_size > 256:
            raise InvalidArgumentError(f"Alphabet size out of range. Size: {alphabet_size}")
        alphabet = [BitStreamCodecSupport.read_unsigned(input_stream, 8) for _ in range(alphabet_size)]
        root = _read_tree(input_stream, alphabet_size)
        leaf_phrases = _collect_phrases(root, alphabet)
        if len(leaf_phrases) > (1 << stream_code_bits):
            raise InvalidArgumentError("Tunstall dictionary exceeds code capacity.")

        decoded_count = 0
        while decoded_count < hint:
            code_index = BitStreamCodecSupport.read_unsigned(input_stream, stream_code_bits)
            if code_index < 0 or code_index >= len(leaf_phrases):
                raise InvalidArgumentError(f"Tunstall code index out of range. Index: {code_index}")
            phrase = leaf_phrases[int(code_index)]
            for symbol in phrase:
                if decoded_count >= hint:
                    break
                output.write_byte(symbol)
                decoded_count += 1


def _replace_child(node: _TunstallNode, old_child: _TunstallNode, new_child: _TunstallNode) -> None:
    stack = [node]
    while stack:
        current = stack.pop()
        children = current.children
        if children is None:
            continue
        for index, child in enumerate(children):
            if child is old_child:
                children[index] = new_child
                return
            stack.append(child)


def _find_child(node: _TunstallNode, symbol: int, alphabet: List[int]) -> Optional[_TunstallNode]:
    children = node.children
    if children is None:
        return None
    for index, alphabet_symbol in enumerate(alphabet):
        if alphabet_symbol == symbol:
            if index < len(children):
                return children[index]
            return None
    return None


def _assign_codes(root: _TunstallNode, leaves: List[_TunstallNode]) -> None:
    stack = [root]
    while stack:
        node = stack.pop()
        children = node.children
        if children is None:
            node.code_index = len(leaves)
            leaves.append(node)
            continue
        for child in reversed(children):
            stack.append(child)


def _write_tree(output: BitOutputStream, root: _TunstallNode) -> None:
    stack: List[Tuple[_TunstallNode, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > _MAXIMUM_TREE_DEPTH:
            raise InvalidArgumentError("Tunstall tree is too deep.")
        if node.is_leaf:
            output.write_bit(0)
            BitStreamCodecSupport.write_unsigned(output, node.symbol, 8)
            continue
        output.write_bit(1)
        children = node.children
        if children is None:
            raise InvalidArgumentError("Malformed Tunstall tree.")
        for child in reversed(children):
            stack.append((child, depth + 1))


def _read_tree(input_stream: BitInputStream, alphabet_size: int) -> _TunstallNode:
    pending: List[Tuple[int, Optional[_TunstallNode]]] = [(0, None)]
    root: Optional[_TunstallNode] = None
    while pending:
        depth, parent = pending.pop()
        if depth > _MAXIMUM_TREE_DEPTH:
            raise InvalidArgumentError("Tunstall tree is too deep.")
        is_internal = bool(input_stream.read_bit())
        if not is_internal:
            symbol = BitStreamCodecSupport.read_unsigned(input_stream, 8)
            node = _TunstallNode(symbol, None, 0.0, 0)
        else:
            node = _TunstallNode(-1, [], 0.0, 0)
            for _ in range(alphabet_size):
                pending.append((depth + 1, node))
        if parent is None:
            root = node
        else:
            children = parent.children
            if children is None:
                raise InvalidArgumentError("Tunstall tree is malformed.")
            children.append(node)
    if root is None:
        raise InvalidArgumentError("Tunstall tree is empty.")
    return root


def _collect_phrases(root: _TunstallNode, alphabet: List[int]) -> List[bytes]:
    leaf_phrases: List[bytes] = []
    stack: List[Tuple[_TunstallNode, bytes]] = [(root, b"")]
    while stack:
        node, phrase = stack.pop()
        children = node.children
        if children is None:
            leaf_phrases.append(phrase)
            continue
        for index in range(len(children) - 1, -1, -1):
            if index < len(alphabet):
                stack.append((children[index], phrase + bytes((alphabet[index],))))
    return leaf_phrases


__all__ = ["TunstallCodec"]
