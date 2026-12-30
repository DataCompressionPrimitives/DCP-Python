"""Prefix-free variable-length codec for bytes using Elias Gamma codes."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.entities.primitives import EliasGammaInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class VaricodeCodec(BitStreamCodec[int | None]):
    """Encode each byte as an Elias Gamma coded symbol."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Varicode")
        for _ in range(length):
            value = BitStreamCodecSupport.read_unsigned(input, 8)
            EliasGammaInteger(value).write_to(output)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Varicode")
        for _ in range(length):
            value = EliasGammaInteger.read_from(input).value
            if value < 0 or value > 255:
                raise InvalidArgumentError(f"Varicode symbol out of range: {value}")
            BitStreamCodecSupport.write_unsigned(output, value, 8)
