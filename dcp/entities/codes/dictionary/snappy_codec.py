"""Snappy block-format codec for byte streams."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.dictionary.lz77_match_finder import Lz77MatchFinder
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_WINDOW_SIZE = 1 << 16
_WINDOW_MASK = _WINDOW_SIZE - 1
_INT_MAX = (1 << 31) - 1


class SnappyCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Encode and decode Snappy literals and copies over DCP streams."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Snappy")
        data = BitStreamCodecSupport.read_bytes(input, length)
        self._write_varint(output, len(data))
        if not data:
            return
        finder = Lz77MatchFinder(data, 65535, 4, 256)
        position = 0
        literal_start = 0
        while position < len(data):
            match = finder.find_longest_match(position)
            finder.insert(position)
            if match.found():
                self._emit_literal(output, data, literal_start, position - literal_start)
                self._emit_copy(output, match.distance, match.length)
                for offset in range(1, match.length):
                    finder.insert(position + offset)
                position += match.length
                literal_start = position
            else:
                position += 1
        self._emit_literal(output, data, literal_start, len(data) - literal_start)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        uncompressed_length = self._read_varint(input)
        if uncompressed_length < 0 or uncompressed_length > _INT_MAX:
            raise InvalidArgumentError(f"Snappy length out of range. Length: {uncompressed_length}")
        if uncompressed_length == 0:
            return
        window = bytearray(_WINDOW_SIZE)
        output_position = 0
        while output_position < uncompressed_length:
            tag = input.read_byte() & 0xFF
            tag_type = tag & 3
            if tag_type == 0:
                code = tag >> 2
                if code < 60:
                    literal_length = code + 1
                else:
                    length_bytes = code - 59
                    value = 0
                    for byte_iter in range(length_bytes):
                        value |= (input.read_byte() & 0xFF) << (8 * byte_iter)
                    literal_length = value + 1
                if literal_length < 0 or literal_length > uncompressed_length - output_position:
                    raise InvalidArgumentError("Snappy literal length out of range.")
                for _ in range(literal_length):
                    value = input.read_byte() & 0xFF
                    output.write_byte(value)
                    window[output_position & _WINDOW_MASK] = value
                    output_position += 1
            else:
                if tag_type == 1:
                    length = 4 + ((tag >> 2) & 0x7)
                    offset = (((tag >> 5) & 0x7) << 8) | (input.read_byte() & 0xFF)
                elif tag_type == 2:
                    length = 1 + (tag >> 2)
                    low = input.read_byte() & 0xFF
                    high = input.read_byte() & 0xFF
                    offset = low | (high << 8)
                else:
                    length = 1 + (tag >> 2)
                    offset = BitStreamCodecSupport.read_little_endian(input, 4)
                if offset < 1 or offset > output_position or offset > _WINDOW_SIZE:
                    raise InvalidArgumentError(
                        f"Snappy copy offset invalid. Offset: {offset} Position: {output_position}"
                    )
                if length > uncompressed_length - output_position:
                    raise InvalidArgumentError("Snappy copy length exceeds output length.")
                for _ in range(length):
                    value = window[(output_position - offset) & _WINDOW_MASK]
                    output.write_byte(value)
                    window[output_position & _WINDOW_MASK] = value
                    output_position += 1

    @staticmethod
    def _emit_literal(output: BitOutputStream, data: bytes, start: int, length: int) -> None:
        if length <= 0:
            return
        length_minus_one = length - 1
        if length_minus_one < 60:
            output.write_byte(length_minus_one << 2)
        else:
            if length_minus_one <= 0xFF:
                length_bytes = 1
            elif length_minus_one <= 0xFFFF:
                length_bytes = 2
            elif length_minus_one <= 0xFFFFFF:
                length_bytes = 3
            else:
                length_bytes = 4
            output.write_byte((59 + length_bytes) << 2)
            for byte_iter in range(length_bytes):
                output.write_byte((length_minus_one >> (8 * byte_iter)) & 0xFF)
        output.write_bytes(data[start : start + length])

    @staticmethod
    def _emit_copy(output: BitOutputStream, offset: int, length: int) -> None:
        remaining = length
        while remaining > 0:
            chunk_length = min(remaining, 64)
            output.write_byte(((chunk_length - 1) << 2) | 2)
            output.write_byte(offset & 0xFF)
            output.write_byte((offset >> 8) & 0xFF)
            remaining -= chunk_length

    @staticmethod
    def _write_varint(output: BitOutputStream, value: int) -> None:
        remaining = value
        while remaining & ~0x7F:
            output.write_byte((remaining & 0x7F) | 0x80)
            remaining >>= 7
        output.write_byte(remaining)

    @staticmethod
    def _read_varint(input: BitInputStream) -> int:
        value = 0
        shift = 0
        while True:
            current_byte = input.read_byte() & 0xFF
            value |= (current_byte & 0x7F) << shift
            if current_byte & 0x80 == 0:
                return value
            shift += 7
            if shift > 35:
                raise InvalidArgumentError("Snappy varint too long.")
