"""Zstandard frame codec using the raw and RLE block subset."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.entities.constants import BITS_IN_A_BYTE
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAGIC = (0x28, 0xB5, 0x2F, 0xFD)
_FRAME_HEADER_FCS_FLAG = 2
_FRAME_HEADER_SINGLE_SEGMENT = 1
_FRAME_HEADER_FCS_BYTES = 4
_MAXIMUM_FRAME_CONTENT_SIZE = 0xFFFFFFFF
_FRAME_HEADER_DESCRIPTOR = (_FRAME_HEADER_FCS_FLAG << 6) | (_FRAME_HEADER_SINGLE_SEGMENT << 5)
_FRAME_CONTENT_SIZE_TWO_BYTE_OFFSET = 256
_BLOCK_HEADER_BYTES = 3
_BLOCK_LAST_FLAG_BITS = 1
_BLOCK_TYPE_BITS = 2
_BLOCK_TYPE_MASK = (1 << _BLOCK_TYPE_BITS) - 1
_BLOCK_SIZE_SHIFT = _BLOCK_LAST_FLAG_BITS + _BLOCK_TYPE_BITS
_BLOCK_SIZE_BITS = _BLOCK_HEADER_BYTES * BITS_IN_A_BYTE - _BLOCK_SIZE_SHIFT
_BLOCK_SIZE_MASK = (1 << _BLOCK_SIZE_BITS) - 1
_MAXIMUM_BLOCK_SIZE = 128 * 1024
_ENCODE_BLOCK_SIZE = _MAXIMUM_BLOCK_SIZE // 2
_BLOCK_TYPE_RAW = 0
_BLOCK_TYPE_RLE = 1
_BUFFER_SIZE = 8192


class ZstandardCodec(BitStreamCodec[int | None]):
    """Encode and decode standard Zstandard frames with raw/RLE blocks."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Zstandard length hint must be non-negative.")
        if hint > _MAXIMUM_FRAME_CONTENT_SIZE:
            raise InvalidArgumentError(f"Zstandard content size out of range: {hint}")
        for byte in _MAGIC:
            output.write_byte(byte)
        output.write_byte(_FRAME_HEADER_DESCRIPTOR)
        BitStreamCodecSupport.write_little_endian(output, hint, _FRAME_HEADER_FCS_BYTES)
        if hint == 0:
            self._write_block_header(output, True, _BLOCK_TYPE_RAW, 0)
            return
        remaining = hint
        while remaining > 0:
            chunk_size = min(_ENCODE_BLOCK_SIZE, remaining)
            chunk = BitStreamCodecSupport.read_bytes(input, chunk_size)
            last_block = chunk_size >= remaining
            first_byte = chunk[0]
            uniform = all(byte == first_byte for byte in chunk[1:])
            if uniform:
                self._write_block_header(output, last_block, _BLOCK_TYPE_RLE, chunk_size)
                output.write_byte(first_byte)
            else:
                self._write_block_header(output, last_block, _BLOCK_TYPE_RAW, chunk_size)
                output.write_bytes(chunk)
            remaining -= chunk_size

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        for expected in _MAGIC:
            if (input.read_byte() & 0xFF) != expected:
                raise InvalidArgumentError("Invalid Zstandard magic number.")
        descriptor = input.read_byte() & 0xFF
        if (descriptor & 0x08) != 0:
            raise InvalidArgumentError("Reserved Zstandard frame header bit is set.")
        fcs_flag = (descriptor >> 6) & 3
        single_segment = ((descriptor >> 5) & 1) != 0
        if ((descriptor >> 2) & 1) != 0:
            raise InvalidArgumentError("Zstandard content checksum is not supported.")
        dictionary_flag = descriptor & 3
        if not single_segment:
            input.read_byte()
        dictionary_bytes = (0, 1, 2, 4)[dictionary_flag]
        for _ in range(dictionary_bytes):
            input.read_byte()
        if fcs_flag == 0:
            fcs_bytes = 1 if single_segment else 0
        elif fcs_flag == 1:
            fcs_bytes = 2
        elif fcs_flag == 2:
            fcs_bytes = 4
        else:
            fcs_bytes = 8
        expected_length = -1
        if fcs_bytes > 0:
            expected_length = BitStreamCodecSupport.read_little_endian(input, fcs_bytes)
            if fcs_bytes == 2:
                expected_length += _FRAME_CONTENT_SIZE_TWO_BYTE_OFFSET
            if expected_length < 0 or expected_length > _MAXIMUM_FRAME_CONTENT_SIZE:
                raise InvalidArgumentError(f"Zstandard content size out of range: {expected_length}")
        decoded_bytes = 0
        last_block = False
        while not last_block:
            block_header = (
                (input.read_byte() & 0xFF) | ((input.read_byte() & 0xFF) << 8) | ((input.read_byte() & 0xFF) << 16)
            )
            last_block = (block_header & 1) != 0
            block_type = (block_header >> _BLOCK_LAST_FLAG_BITS) & _BLOCK_TYPE_MASK
            block_size = (block_header >> _BLOCK_SIZE_SHIFT) & _BLOCK_SIZE_MASK
            if block_size > _MAXIMUM_BLOCK_SIZE:
                raise InvalidArgumentError(f"Zstandard block size exceeds maximum: {block_size}")
            if block_type == _BLOCK_TYPE_RAW:
                remaining = block_size
                while remaining > 0:
                    chunk_size = min(_BUFFER_SIZE, remaining)
                    output.write_bytes(BitStreamCodecSupport.read_bytes(input, chunk_size))
                    remaining -= chunk_size
                    decoded_bytes += chunk_size
            elif block_type == _BLOCK_TYPE_RLE:
                value = input.read_byte() & 0xFF
                fill_size = min(_BUFFER_SIZE, block_size)
                if fill_size > 0:
                    repeated = bytes([value]) * fill_size
                    remaining = block_size
                    while remaining > 0:
                        chunk_size = min(fill_size, remaining)
                        output.write_bytes(repeated[:chunk_size])
                        remaining -= chunk_size
                        decoded_bytes += chunk_size
            elif block_type == 2:
                raise InvalidArgumentError("Compressed Zstandard blocks are not supported by this codec subset.")
            else:
                raise InvalidArgumentError("Reserved Zstandard block type.")
            if decoded_bytes > _MAXIMUM_FRAME_CONTENT_SIZE:
                raise InvalidArgumentError("Zstandard output too large.")
        if expected_length >= 0 and decoded_bytes != expected_length:
            raise InvalidArgumentError(
                f"Zstandard content size mismatch. Expected: {expected_length} Actual: {decoded_bytes}"
            )
        if hint is not None and hint != decoded_bytes:
            raise InvalidArgumentError(f"Zstandard length hint mismatch. Expected: {hint} Actual: {decoded_bytes}")

    @staticmethod
    def _write_block_header(output: BitOutputStream, last_block: bool, block_type: int, block_size: int) -> None:
        header = (1 if last_block else 0) | (block_type << _BLOCK_LAST_FLAG_BITS) | (block_size << _BLOCK_SIZE_SHIFT)
        output.write_byte(header & 0xFF)
        output.write_byte((header >> 8) & 0xFF)
        output.write_byte((header >> 16) & 0xFF)
