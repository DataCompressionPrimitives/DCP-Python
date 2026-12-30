"""Adaptive order-0 range codec for byte arrays."""

from __future__ import annotations

from typing import Optional

from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import AdaptiveFrequencyModel
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_TOP = 1 << 24
_BOT = 1 << 16
_MASK = 0xFFFFFFFF


class RangeCodec(ByteCodec):
    """Range codec with byte renormalization and an adapting model."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Range length hint must be non-negative.")
        if hint == 0:
            return
        model = AdaptiveFrequencyModel()
        low = 0
        range_value = _MASK
        for _ in range(hint):
            symbol = input_stream.read_byte() & 0xFF
            symbol_low = model.cumulative(symbol)
            symbol_high = symbol_low + model.frequency(symbol)
            range_value //= model.total
            low = (low + symbol_low * range_value) & _MASK
            range_value = (range_value * (symbol_high - symbol_low)) & _MASK
            while True:
                shifted_range = (low + range_value) & _MASK
                top_bits = (low ^ shifted_range) & _MASK
                if top_bits < _TOP:
                    pass
                elif range_value < _BOT:
                    range_value = (-low) & (_BOT - 1)
                else:
                    break
                output.write_byte((low >> 24) & 0xFF)
                range_value = (range_value << 8) & _MASK
                low = (low << 8) & _MASK
            model.update(symbol)
        for _ in range(4):
            output.write_byte((low >> 24) & 0xFF)
            low = (low << 8) & _MASK
        for _ in range(4):
            output.write_byte(0)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Range length hint must be non-negative.")
        if hint == 0:
            return
        model = AdaptiveFrequencyModel()
        code = 0
        for _ in range(4):
            code = ((code << 8) | (input_stream.read_byte() & 0xFF)) & _MASK
        low = 0
        range_value = _MASK
        for _ in range(hint):
            range_value //= model.total
            offset = (code - low) & _MASK
            value = offset // range_value
            symbol = model.symbol_for_value(value)
            symbol_low = model.cumulative(symbol)
            symbol_high = symbol_low + model.frequency(symbol)
            low = (low + symbol_low * range_value) & _MASK
            range_value = (range_value * (symbol_high - symbol_low)) & _MASK
            while True:
                shifted_range = (low + range_value) & _MASK
                top_bits = (low ^ shifted_range) & _MASK
                if top_bits < _TOP:
                    pass
                elif range_value < _BOT:
                    range_value = (-low) & (_BOT - 1)
                else:
                    break
                code = ((code << 8) | (input_stream.read_byte() & 0xFF)) & _MASK
                range_value = (range_value << 8) & _MASK
                low = (low << 8) & _MASK
            output.write_byte(symbol)
            model.update(symbol)


__all__ = ["RangeCodec"]
