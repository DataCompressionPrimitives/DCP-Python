"""Prediction by Partial Matching (PPM) codec for byte streams."""

from __future__ import annotations

from typing import Dict, List, Optional

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAXIMUM_ORDER = 5
_RESCALE_THRESHOLD = 1 << 14
_SYMBOL_COUNT = 256
_HISTORY_MASK = (1 << (_MAXIMUM_ORDER * 8)) - 1


class _Context:
    __slots__ = ("counts", "total", "distinct")

    def __init__(self) -> None:
        self.counts: List[int] = [0] * _SYMBOL_COUNT
        self.total = 0
        self.distinct = 0

    def increment(self, symbol: int) -> None:
        if self.counts[symbol] == 0:
            self.distinct += 1
        self.counts[symbol] += 1
        self.total += 1
        if self.total >= _RESCALE_THRESHOLD:
            self.total = 0
            self.distinct = 0
            for index in range(_SYMBOL_COUNT):
                if self.counts[index] > 0:
                    self.counts[index] = (self.counts[index] + 1) >> 1
                    self.total += self.counts[index]
                    self.distinct += 1


def _context_key(history: int, order: int) -> int:
    if order == 0:
        return 0
    mask = (1 << (order * 8)) - 1
    return (order << 56) | (history & mask)


def _update_contexts(contexts: Dict[int, _Context], history: int, history_length: int, symbol: int) -> None:
    for order in range(0, min(_MAXIMUM_ORDER, history_length) + 1):
        key = _context_key(history, order)
        context = contexts.get(key)
        if context is None:
            context = _Context()
            contexts[key] = context
        context.increment(symbol)


class PpmCodec(ByteCodec):
    """PPM codec with contexts up to order 5 and escape method C."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("PPM length hint must be non-negative.")
        contexts: Dict[int, _Context] = {}
        encoder = ArithmeticCodingEngine.Encoder(output)
        history = 0
        history_length = 0
        for _ in range(hint):
            symbol = input_stream.read_byte() & 0xFF
            found = False
            for order in range(min(_MAXIMUM_ORDER, history_length), -1, -1):
                context = contexts.get(_context_key(history, order))
                if context is None:
                    continue
                escape_weight = context.distinct
                total_weight = context.total + escape_weight
                symbol_count = context.counts[symbol]
                if symbol_count > 0:
                    cumulative = 0
                    for candidate in range(symbol):
                        cumulative += context.counts[candidate]
                    encoder.encode(cumulative, cumulative + symbol_count, total_weight)
                    found = True
                    break
                encoder.encode(context.total, total_weight, total_weight)
            if not found:
                encoder.encode(symbol, symbol + 1, _SYMBOL_COUNT)
            _update_contexts(contexts, history, history_length, symbol)
            history = ((history << 8) | symbol) & _HISTORY_MASK
            if history_length < _MAXIMUM_ORDER:
                history_length += 1
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, 32)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("PPM length hint must be non-negative.")
        contexts: Dict[int, _Context] = {}
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        history = 0
        history_length = 0
        for _ in range(hint):
            symbol = -1
            for order in range(min(_MAXIMUM_ORDER, history_length), -1, -1):
                context = contexts.get(_context_key(history, order))
                if context is None:
                    continue
                escape_weight = context.distinct
                total_weight = context.total + escape_weight
                value = decoder.value(total_weight)
                if value < context.total:
                    cumulative = 0
                    for candidate in range(_SYMBOL_COUNT):
                        next_value = cumulative + context.counts[candidate]
                        if value < next_value:
                            symbol = candidate
                            decoder.update(cumulative, next_value, total_weight)
                            break
                        cumulative = next_value
                    if symbol < 0:
                        raise InvalidArgumentError("PPM context decoding failed.")
                    break
                decoder.update(context.total, total_weight, total_weight)
            if symbol < 0:
                value = decoder.value(_SYMBOL_COUNT)
                if value < 0 or value >= _SYMBOL_COUNT:
                    raise InvalidArgumentError("PPM order -1 value out of range.")
                symbol = int(value)
                decoder.update(symbol, symbol + 1, _SYMBOL_COUNT)
            output.write_byte(symbol)
            _update_contexts(contexts, history, history_length, symbol)
            history = ((history << 8) | symbol) & _HISTORY_MASK
            if history_length < _MAXIMUM_ORDER:
                history_length += 1


__all__ = ["PpmCodec"]
