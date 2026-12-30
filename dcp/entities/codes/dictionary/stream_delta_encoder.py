"""Streaming byte delta codec using modulo-256 differences."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.io import BitInputStream, BitOutputStream


class StreamDeltaEncoder(BitStreamCodec[int | None]):
    """Encode and decode byte streams as modulo-256 differences."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Stream delta")
        previous = 0
        for _ in range(length):
            current = input.read_byte() & 0xFF
            output.write_byte((current - previous) & 0xFF)
            previous = current

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Stream delta")
        previous = 0
        for _ in range(length):
            previous = (previous + (input.read_byte() & 0xFF)) & 0xFF
            output.write_byte(previous)
