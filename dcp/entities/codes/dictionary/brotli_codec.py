"""Lightweight Brotli-style LZ77 codec for byte streams."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.dictionary.lz77_match_finder import Lz77MatchFinder
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_WINDOW_BITS = 16
_WINDOW_SIZE = 1 << _WINDOW_BITS
_MAXIMUM_DISTANCE = _WINDOW_SIZE - 1
_MINIMUM_MATCH = 3
_MATCH_LENGTH_BITS = 8
_MAXIMUM_MATCH = _MINIMUM_MATCH + (1 << _MATCH_LENGTH_BITS) - 1


class BrotliCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Encode byte streams with 16-bit distances and 8-bit match lengths."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Brotli")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input, length)
        finder = Lz77MatchFinder(data, _MAXIMUM_DISTANCE, _MINIMUM_MATCH, _MAXIMUM_MATCH)
        position = 0
        while position < len(data):
            match = finder.find_longest_match(position)
            if match.found():
                output.write_bit(Bit.TRUE)
                BitStreamCodecSupport.write_unsigned(output, match.distance, _WINDOW_BITS)
                BitStreamCodecSupport.write_unsigned(output, match.length - _MINIMUM_MATCH, _MATCH_LENGTH_BITS)
                for offset in range(match.length):
                    finder.insert(position + offset)
                position += match.length
            else:
                output.write_bit(Bit.FALSE)
                BitStreamCodecSupport.write_unsigned(output, data[position], 8)
                finder.insert(position)
                position += 1

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Brotli")
        window = bytearray(_WINDOW_SIZE)
        output_position = 0
        while output_position < length:
            is_match = bool(input.read_bit())
            if not is_match:
                literal = BitStreamCodecSupport.read_unsigned(input, 8)
                window[output_position % _WINDOW_SIZE] = literal
                output.write_byte(literal)
                output_position += 1
            else:
                distance = BitStreamCodecSupport.read_unsigned(input, _WINDOW_BITS)
                match_length = BitStreamCodecSupport.read_unsigned(input, _MATCH_LENGTH_BITS) + _MINIMUM_MATCH
                if distance < 1 or distance > output_position:
                    raise InvalidArgumentError(
                        f"Invalid Brotli distance. Distance: {distance} Position: {output_position}"
                    )
                if output_position + match_length > length:
                    raise InvalidArgumentError("Brotli match exceeds declared output length.")
                for _ in range(match_length):
                    value = window[(output_position - distance) % _WINDOW_SIZE]
                    window[output_position % _WINDOW_SIZE] = value
                    output.write_byte(value)
                    output_position += 1
