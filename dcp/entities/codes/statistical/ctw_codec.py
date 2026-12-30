"""Context Tree Weighting (CTW style) codec for byte arrays."""

from __future__ import annotations

import math
from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_PROBABILITY_SCALE = 65536.0
_BINARY_TOTAL = 65536
_HALF_LOG = math.log(0.5)


class _Node:
    __slots__ = ("zero_count", "one_count", "log_kt", "log_pw", "child_zero", "child_one")

    def __init__(self) -> None:
        self.zero_count = 0
        self.one_count = 0
        self.log_kt = 0.0
        self.log_pw = 0.0
        self.child_zero: Optional[_Node] = None
        self.child_one: Optional[_Node] = None


class _Model:
    __slots__ = (
        "depth",
        "root",
        "path",
        "saved_zero",
        "saved_one",
        "saved_log_kt",
        "saved_log_pw",
    )

    def __init__(self, depth: int) -> None:
        self.depth = depth
        self.root = _Node()
        self.path: List[_Node] = [self.root] * (depth + 1)
        self.saved_zero: List[int] = [0] * (depth + 1)
        self.saved_one: List[int] = [0] * (depth + 1)
        self.saved_log_kt: List[float] = [0.0] * (depth + 1)
        self.saved_log_pw: List[float] = [0.0] * (depth + 1)

    def prepare_path(self, history: int) -> None:
        self.path[0] = self.root
        node = self.root
        for depth_index in range(1, self.depth + 1):
            branch = (history >> (depth_index - 1)) & 1
            if branch == 0:
                child = node.child_zero
                if child is None:
                    child = _Node()
                    node.child_zero = child
            else:
                child = node.child_one
                if child is None:
                    child = _Node()
                    node.child_one = child
            self.path[depth_index] = child
            node = child

    def candidate_log_pw(self, bit: int) -> float:
        self._save_path()
        self._apply_update(bit)
        result = self.root.log_pw
        self._restore_path()
        return result

    def commit(self, bit: int) -> None:
        self._apply_update(bit)

    def _save_path(self) -> None:
        for depth_index in range(self.depth + 1):
            node = self.path[depth_index]
            self.saved_zero[depth_index] = node.zero_count
            self.saved_one[depth_index] = node.one_count
            self.saved_log_kt[depth_index] = node.log_kt
            self.saved_log_pw[depth_index] = node.log_pw

    def _restore_path(self) -> None:
        for depth_index in range(self.depth + 1):
            node = self.path[depth_index]
            node.zero_count = self.saved_zero[depth_index]
            node.one_count = self.saved_one[depth_index]
            node.log_kt = self.saved_log_kt[depth_index]
            node.log_pw = self.saved_log_pw[depth_index]

    def _apply_update(self, bit: int) -> None:
        for depth_index in range(self.depth + 1):
            node = self.path[depth_index]
            total = node.zero_count + node.one_count
            old_count = node.zero_count if bit == 0 else node.one_count
            node.log_kt += math.log(old_count + 0.5) - math.log(total + 1.0)
            if bit == 0:
                node.zero_count += 1
            else:
                node.one_count += 1
        for depth_index in range(self.depth, -1, -1):
            node = self.path[depth_index]
            if depth_index == self.depth:
                node.log_pw = node.log_kt
            else:
                child_zero_log_pw = 0.0 if node.child_zero is None else node.child_zero.log_pw
                child_one_log_pw = 0.0 if node.child_one is None else node.child_one.log_pw
                node.log_pw = _log_add_exp(
                    _HALF_LOG + node.log_kt,
                    _HALF_LOG + child_zero_log_pw + child_one_log_pw,
                )


def _log_add_exp(first: float, second: float) -> float:
    if first == float("-inf"):
        return second
    if second == float("-inf"):
        return first
    maximum = max(first, second)
    return maximum + math.log1p(math.exp(-abs(first - second)))


def _scaled_zero_probability(before_log_pw: float, zero_log_pw: float) -> int:
    probability_zero = math.exp(zero_log_pw - before_log_pw)
    if math.isnan(probability_zero) or probability_zero <= 0.0:
        probability_zero = 1.0 / _PROBABILITY_SCALE
    elif probability_zero >= 1.0:
        probability_zero = 1.0 - (1.0 / _PROBABILITY_SCALE)
    scaled = math.floor(probability_zero * _PROBABILITY_SCALE + 0.5)
    if scaled < 1:
        scaled = 1
    if scaled >= _BINARY_TOTAL:
        scaled = _BINARY_TOTAL - 1
    return int(scaled)


class CtwCodec(ByteCodec):
    """CTW-style codec mixing KT estimators over a bounded context tree."""

    def __init__(self, depth: int = 8) -> None:
        if depth < 1 or depth > 12:
            raise InvalidArgumentError(f"CTW depth must be in range 1-12. Depth: {depth}")
        self._depth = depth

    @property
    def depth(self) -> int:
        return self._depth

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("CTW length hint must be non-negative.")
        if hint == 0:
            return
        BitStreamCodecSupport.write_unsigned(output, self._depth, 8)
        model = _Model(self._depth)
        encoder = ArithmeticCodingEngine.Encoder(output)
        history_mask = (1 << self._depth) - 1
        history = 0
        for _ in range(hint):
            input_byte = input_stream.read_byte() & 0xFF
            for bit_index in range(7, -1, -1):
                bit = (input_byte >> bit_index) & 1
                model.prepare_path(history)
                before = model.root.log_pw
                zero_after = model.candidate_log_pw(0)
                _ = model.candidate_log_pw(1)
                zero_weight = _scaled_zero_probability(before, zero_after)
                if bit == 0:
                    encoder.encode(0, zero_weight, _BINARY_TOTAL)
                else:
                    encoder.encode(zero_weight, _BINARY_TOTAL, _BINARY_TOTAL)
                model.commit(bit)
                history = ((history << 1) | bit) & history_mask
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, 32)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("CTW length hint must be non-negative.")
        if hint == 0:
            return
        stream_depth = BitStreamCodecSupport.read_unsigned(input_stream, 8)
        if stream_depth < 1 or stream_depth > 12:
            raise InvalidArgumentError(f"CTW depth out of range. Depth: {stream_depth}")
        model = _Model(stream_depth)
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        history_mask = (1 << stream_depth) - 1
        history = 0
        for _ in range(hint):
            value = 0
            for _ in range(8):
                model.prepare_path(history)
                before = model.root.log_pw
                zero_after = model.candidate_log_pw(0)
                _ = model.candidate_log_pw(1)
                zero_weight = _scaled_zero_probability(before, zero_after)
                symbol_value = decoder.value(_BINARY_TOTAL)
                if symbol_value < zero_weight:
                    bit = 0
                    decoder.update(0, zero_weight, _BINARY_TOTAL)
                else:
                    bit = 1
                    decoder.update(zero_weight, _BINARY_TOTAL, _BINARY_TOTAL)
                model.commit(bit)
                history = ((history << 1) | bit) & history_mask
                value = (value << 1) | bit
            output.write_byte(value)


__all__ = ["CtwCodec"]
