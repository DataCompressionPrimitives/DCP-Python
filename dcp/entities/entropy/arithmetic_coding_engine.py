"""Shared 32-bit arithmetic coding engine for multi-symbol and binary codecs."""

from __future__ import annotations

from dcp.entities.bit import Bit
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MASK_64 = (1 << 64) - 1


def _wrap_signed_64(value: int) -> int:
    value &= _MASK_64
    return value - (1 << 64) if value >= (1 << 63) else value


def _truncate_divide(value: int, divisor: int) -> int:
    quotient = abs(value) // divisor
    return quotient if value >= 0 else -quotient


class ArithmeticCodingEngine:
    """Shared 32-bit arithmetic coder constants and nested coder classes."""

    MASK = (1 << 32) - 1
    HALF = 1 << 31
    QUARTER = 1 << 30
    THREE_QUARTERS = QUARTER * 3

    class Encoder:
        """Streaming arithmetic encoder writing bits to a bit output stream."""

        def __init__(self, bit_output_stream: BitOutputStream) -> None:
            self._bit_output_stream = bit_output_stream
            self._low = 0
            self._high = ArithmeticCodingEngine.MASK
            self._pending_bits = 0

        def encode(self, symbol_low: int, symbol_high: int, total: int) -> None:
            """Encode the interval ``[symbol_low, symbol_high)`` out of ``total``."""

            if total <= 0:
                raise InvalidArgumentError("Total must be positive.")
            range_size = self._high - self._low + 1
            new_low = _wrap_signed_64(self._low + _truncate_divide(_wrap_signed_64(range_size * symbol_low), total))
            new_high = _wrap_signed_64(
                self._low + _truncate_divide(_wrap_signed_64(range_size * symbol_high), total) - 1
            )
            self._low = new_low
            self._high = new_high
            while True:
                if self._high < ArithmeticCodingEngine.HALF:
                    self._output_bit(False)
                    self._output_pending_bits(True)
                elif self._low >= ArithmeticCodingEngine.HALF:
                    self._output_bit(True)
                    self._output_pending_bits(False)
                    self._low -= ArithmeticCodingEngine.HALF
                    self._high -= ArithmeticCodingEngine.HALF
                elif self._low >= ArithmeticCodingEngine.QUARTER and self._high < ArithmeticCodingEngine.THREE_QUARTERS:
                    self._pending_bits += 1
                    self._low -= ArithmeticCodingEngine.QUARTER
                    self._high -= ArithmeticCodingEngine.QUARTER
                else:
                    break
                self._low = (self._low << 1) & ArithmeticCodingEngine.MASK
                self._high = ((self._high << 1) | 1) & ArithmeticCodingEngine.MASK

        def finish(self) -> None:
            """Flush the final code value."""

            self._pending_bits += 1
            if self._low < ArithmeticCodingEngine.QUARTER:
                self._output_bit(False)
                self._output_pending_bits(True)
            else:
                self._output_bit(True)
                self._output_pending_bits(False)

        def _output_pending_bits(self, bit_value: bool) -> None:
            for _ in range(self._pending_bits):
                self._output_bit(bit_value)
            self._pending_bits = 0

        def _output_bit(self, bit_value: bool) -> None:
            self._bit_output_stream.write_bit(Bit.TRUE if bit_value else Bit.FALSE)

    class Decoder:
        """Streaming arithmetic decoder reading bits from a bit input stream."""

        def __init__(self, bit_input_stream: BitInputStream) -> None:
            self._bit_input_stream = bit_input_stream
            self._low = 0
            self._high = ArithmeticCodingEngine.MASK
            code = 0
            for _ in range(32):
                code = ((code << 1) | int(bit_input_stream.read_bit())) & ArithmeticCodingEngine.MASK
            self._code = code

        def value(self, total: int) -> int:
            """Return the scaled code value for the given total."""

            if total <= 0:
                raise InvalidArgumentError("Total must be positive.")
            range_size = self._high - self._low + 1
            difference = _wrap_signed_64(_wrap_signed_64(self._code - self._low) + 1)
            numerator = _wrap_signed_64(_wrap_signed_64(difference * total) - 1)
            return _truncate_divide(numerator, range_size)

        def update(self, symbol_low: int, symbol_high: int, total: int) -> None:
            """Narrow the interval to the decoded symbol and renormalize."""

            if total <= 0:
                raise InvalidArgumentError("Total must be positive.")
            range_size = self._high - self._low + 1
            new_low = _wrap_signed_64(self._low + _truncate_divide(_wrap_signed_64(range_size * symbol_low), total))
            new_high = _wrap_signed_64(
                self._low + _truncate_divide(_wrap_signed_64(range_size * symbol_high), total) - 1
            )
            self._low = new_low
            self._high = new_high
            while True:
                if self._high < ArithmeticCodingEngine.HALF:
                    pass
                elif self._low >= ArithmeticCodingEngine.HALF:
                    self._low -= ArithmeticCodingEngine.HALF
                    self._high -= ArithmeticCodingEngine.HALF
                    self._code -= ArithmeticCodingEngine.HALF
                elif self._low >= ArithmeticCodingEngine.QUARTER and self._high < ArithmeticCodingEngine.THREE_QUARTERS:
                    self._low -= ArithmeticCodingEngine.QUARTER
                    self._high -= ArithmeticCodingEngine.QUARTER
                    self._code -= ArithmeticCodingEngine.QUARTER
                else:
                    break
                self._low = (self._low << 1) & ArithmeticCodingEngine.MASK
                self._high = ((self._high << 1) | 1) & ArithmeticCodingEngine.MASK
                self._code = ((self._code << 1) | int(self._bit_input_stream.read_bit())) & ArithmeticCodingEngine.MASK


Encoder = ArithmeticCodingEngine.Encoder
Decoder = ArithmeticCodingEngine.Decoder
