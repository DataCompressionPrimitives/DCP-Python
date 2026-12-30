"""Fixed-order N-gram (Markov context) codec for byte streams."""

from __future__ import annotations

from typing import Dict, List, Optional

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAXIMUM_ORDER = 6
_DEFAULT_ORDER = 4
_RESCALE_THRESHOLD = 1 << 14
_SYMBOL_COUNT = 256
_HISTORY_MASK = (1 << (_MAXIMUM_ORDER * 8)) - 1


class _Context:
    __slots__ = ("counts", "total")

    def __init__(self) -> None:
        self.counts: List[int] = [0] * _SYMBOL_COUNT
        self.total = 0

    def increment(self, symbol: int) -> None:
        self.counts[symbol] += 1
        self.total += 1
        if self.total >= _RESCALE_THRESHOLD:
            self.total = 0
            for index in range(_SYMBOL_COUNT):
                self.counts[index] = (self.counts[index] + 1) >> 1
                self.total += self.counts[index]


def _context_key(history: int, history_length: int, order: int) -> int:
    bounded_length = min(order, history_length)
    if bounded_length == 0:
        return 0
    mask = (1 << (bounded_length * 8)) - 1
    return (bounded_length << 56) | (history & mask)


class NgramCodec(ByteCodec):
    """Fixed-order N-gram codec with smoothed per-context counts."""

    def __init__(self, order: int = _DEFAULT_ORDER) -> None:
        if order < 1 or order > _MAXIMUM_ORDER:
            raise InvalidArgumentError(f"N-gram order must be in range 1-6. Order: {order}")
        self._order = order

    @property
    def order(self) -> int:
        return self._order

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("N-gram length hint must be non-negative.")
        BitStreamCodecSupport.write_unsigned(output, self._order, 8)
        contexts: Dict[int, _Context] = {}
        encoder = ArithmeticCodingEngine.Encoder(output)
        history = 0
        history_length = 0
        for _ in range(hint):
            symbol = input_stream.read_byte() & 0xFF
            key = _context_key(history, history_length, self._order)
            context = contexts.get(key)
            if context is None:
                context = _Context()
                contexts[key] = context
            total_weight = context.total + _SYMBOL_COUNT
            cumulative = 0
            for candidate in range(symbol):
                cumulative += context.counts[candidate] + 1
            weight = context.counts[symbol] + 1
            encoder.encode(cumulative, cumulative + weight, total_weight)
            context.increment(symbol)
            history = ((history << 8) | symbol) & _HISTORY_MASK
            if history_length < _MAXIMUM_ORDER:
                history_length += 1
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, 32)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("N-gram length hint must be non-negative.")
        decoded_order = BitStreamCodecSupport.read_unsigned(input_stream, 8)
        if decoded_order < 1 or decoded_order > _MAXIMUM_ORDER:
            raise InvalidArgumentError(f"N-gram order out of range. Order: {decoded_order}")
        contexts: Dict[int, _Context] = {}
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        history = 0
        history_length = 0
        for _ in range(hint):
            key = _context_key(history, history_length, decoded_order)
            context = contexts.get(key)
            if context is None:
                context = _Context()
                contexts[key] = context
            total_weight = context.total + _SYMBOL_COUNT
            value = decoder.value(total_weight)
            cumulative = 0
            symbol = -1
            for candidate in range(_SYMBOL_COUNT):
                weight = context.counts[candidate] + 1
                if value < cumulative + weight:
                    symbol = candidate
                    decoder.update(cumulative, cumulative + weight, total_weight)
                    break
                cumulative += weight
            if symbol < 0:
                raise InvalidArgumentError("N-gram decoded symbol out of range.")
            context.increment(symbol)
            output.write_byte(symbol)
            history = ((history << 8) | symbol) & _HISTORY_MASK
            if history_length < _MAXIMUM_ORDER:
                history_length += 1


__all__ = ["NgramCodec"]
