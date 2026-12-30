"""Context-Adaptive Binary Arithmetic Coding (CABAC style) codec."""

from __future__ import annotations

from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_CONTEXT_COUNT = 16
_RESCALE_THRESHOLD = 1 << 15


class _BinaryModel:
    __slots__ = ("zero_counts", "one_counts")

    def __init__(self) -> None:
        self.zero_counts: List[int] = [1] * _CONTEXT_COUNT
        self.one_counts: List[int] = [1] * _CONTEXT_COUNT

    def zero_count(self, context: int) -> int:
        return self.zero_counts[context]

    def total_count(self, context: int) -> int:
        return self.zero_counts[context] + self.one_counts[context]

    def update(self, context: int, bit: int) -> None:
        if bit == 0:
            self.zero_counts[context] += 1
        else:
            self.one_counts[context] += 1
        if self.zero_counts[context] + self.one_counts[context] >= _RESCALE_THRESHOLD:
            self.zero_counts[context] = (self.zero_counts[context] + 1) >> 1
            self.one_counts[context] = (self.one_counts[context] + 1) >> 1


class CabacCodec(ByteCodec):
    """CABAC-style codec binarizing each byte MSB-first with binary contexts."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("CABAC length hint must be non-negative.")
        if hint == 0:
            return
        model = _BinaryModel()
        encoder = ArithmeticCodingEngine.Encoder(output)
        for _ in range(hint):
            input_byte = input_stream.read_byte() & 0xFF
            previous_bit = 0
            for bit_index in range(7, -1, -1):
                bit = (input_byte >> bit_index) & 1
                context = (bit_index << 1) | previous_bit
                zero_count = model.zero_count(context)
                total = model.total_count(context)
                if bit == 0:
                    encoder.encode(0, zero_count, total)
                else:
                    encoder.encode(zero_count, total, total)
                model.update(context, bit)
                previous_bit = bit
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, 32)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("CABAC length hint must be non-negative.")
        if hint == 0:
            return
        model = _BinaryModel()
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        for _ in range(hint):
            previous_bit = 0
            value = 0
            for bit_index in range(7, -1, -1):
                context = (bit_index << 1) | previous_bit
                zero_count = model.zero_count(context)
                total = model.total_count(context)
                symbol_value = decoder.value(total)
                if symbol_value < zero_count:
                    bit = 0
                    decoder.update(0, zero_count, total)
                else:
                    bit = 1
                    decoder.update(zero_count, total, total)
                model.update(context, bit)
                previous_bit = bit
                value = (value << 1) | bit
            output.write_byte(value)


__all__ = ["CabacCodec"]
