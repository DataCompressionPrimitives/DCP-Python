"""Associative context coder (ACB style) for byte arrays."""

from __future__ import annotations

from typing import Dict, List, Optional

from dcp.entities.bit import Bit, BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.primitives import UnaryInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_CONTEXT_ORDER = 4
_CONTEXT_MASK = 0xFFFFFFFF


class AcbCodec(ByteCodec):
    """Associative context coder with move-to-front prediction lists."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("ACB length hint must be non-negative.")
        contexts: Dict[int, List[int]] = {}
        history = 0
        history_length = 0
        for _ in range(hint):
            symbol = input_stream.read_byte() & 0xFF
            key = _context_key(history, history_length)
            predictions = contexts.get(key)
            position = -1
            if predictions is not None and symbol in predictions:
                position = predictions.index(symbol)
            if position >= 0 and predictions is not None:
                output.write_bit(Bit.TRUE)
                UnaryInteger(position).write_to(output)
                predictions.pop(position)
                predictions.insert(0, symbol)
            else:
                output.write_bit(Bit.FALSE)
                BitStreamCodecSupport.write_unsigned(output, symbol, 8)
                if predictions is None:
                    predictions = []
                    contexts[key] = predictions
                if symbol not in predictions:
                    predictions.insert(0, symbol)
            history = ((history << 8) | symbol) & _CONTEXT_MASK
            history_length += 1

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("ACB length hint must be non-negative.")
        contexts: Dict[int, List[int]] = {}
        history = 0
        history_length = 0
        for _ in range(hint):
            key = _context_key(history, history_length)
            predictions = contexts.get(key)
            if bool(input_stream.read_bit()):
                if predictions is None or len(predictions) == 0:
                    raise InvalidArgumentError("ACB hit in empty prediction list.")
                position = int(UnaryInteger.read_from(input_stream).value)
                if position < 0 or position >= len(predictions):
                    raise InvalidArgumentError(f"ACB index out of range. Index: {position}")
                symbol = predictions.pop(position)
                predictions.insert(0, symbol)
            else:
                symbol = BitStreamCodecSupport.read_unsigned(input_stream, 8)
                if predictions is None:
                    predictions = []
                    contexts[key] = predictions
                if symbol not in predictions:
                    predictions.insert(0, symbol)
            output.write_byte(symbol)
            history = ((history << 8) | symbol) & _CONTEXT_MASK
            history_length += 1


def _context_key(history: int, history_length: int) -> int:
    bounded_length = min(_CONTEXT_ORDER, history_length)
    return (bounded_length << 32) | (history & _CONTEXT_MASK)


__all__ = ["AcbCodec"]
