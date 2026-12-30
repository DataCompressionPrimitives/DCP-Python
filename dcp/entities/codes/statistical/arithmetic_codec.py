"""Adaptive order-0 arithmetic codec for byte arrays."""

from __future__ import annotations

from typing import Optional

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import AdaptiveFrequencyModel, ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_TOTAL_FREQUENCY_WIDTH = 32


class ArithmeticCodec(ByteCodec):
    """Arithmetic codec using an adapting order-0 frequency model."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Arithmetic length hint must be non-negative.")
        if hint == 0:
            return
        model = AdaptiveFrequencyModel()
        encoder = ArithmeticCodingEngine.Encoder(output)
        for _ in range(hint):
            symbol = input_stream.read_byte() & 0xFF
            symbol_low = model.cumulative(symbol)
            symbol_high = symbol_low + model.frequency(symbol)
            encoder.encode(symbol_low, symbol_high, model.total)
            model.update(symbol)
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, _TOTAL_FREQUENCY_WIDTH)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Arithmetic length hint must be non-negative.")
        if hint == 0:
            return
        model = AdaptiveFrequencyModel()
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        for _ in range(hint):
            value = decoder.value(model.total)
            symbol = model.symbol_for_value(value)
            symbol_low = model.cumulative(symbol)
            symbol_high = symbol_low + model.frequency(symbol)
            decoder.update(symbol_low, symbol_high, model.total)
            model.update(symbol)
            output.write_byte(symbol)


__all__ = ["ArithmeticCodec"]
