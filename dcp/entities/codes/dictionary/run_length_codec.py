"""Run-length encoding codec for byte streams."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAXIMUM_RUN_LENGTH = 65535


class RunLengthCodec(BitStreamCodec[int | None]):
    """Encode runs of identical bytes as symbol plus 16-bit run length triples."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Run-length")
        remaining = length
        if remaining == 0:
            return
        current_symbol = BitStreamCodecSupport.read_unsigned(input, 8)
        run_length = 1
        remaining -= 1
        while remaining > 0:
            next_symbol = BitStreamCodecSupport.read_unsigned(input, 8)
            remaining -= 1
            if next_symbol == current_symbol and run_length < _MAXIMUM_RUN_LENGTH:
                run_length += 1
            else:
                self._emit_run(output, current_symbol, run_length)
                current_symbol = next_symbol
                run_length = 1
        self._emit_run(output, current_symbol, run_length)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Run-length")
        produced = 0
        while produced < length:
            symbol = BitStreamCodecSupport.read_unsigned(input, 8)
            run_length = BitStreamCodecSupport.read_unsigned(input, 16)
            if run_length < 1:
                raise InvalidArgumentError("Run length zero is invalid.")
            if produced + run_length > length:
                raise InvalidArgumentError("Run length exceeds hinted output size.")
            for _ in range(run_length):
                output.write_byte(symbol)
            produced += run_length

    @staticmethod
    def _emit_run(output: BitOutputStream, symbol: int, run_length: int) -> None:
        BitStreamCodecSupport.write_unsigned(output, symbol, 8)
        BitStreamCodecSupport.write_unsigned(output, run_length, 16)
