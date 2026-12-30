"""Minimal baseline-JPEG encoder for 8-bit grayscale images."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.lossy import ScalarQuantizer
from dcp.entities.signal import DiscreteCosineTransform
from dcp.errors import InvalidArgumentError
from dcp.util import zigzag_order

ZIGZAG = tuple(zigzag_order(8))

QUANTIZATION = (
    16,
    11,
    10,
    16,
    24,
    40,
    51,
    61,
    12,
    12,
    14,
    19,
    26,
    58,
    60,
    55,
    14,
    13,
    16,
    24,
    40,
    57,
    69,
    56,
    14,
    17,
    22,
    29,
    51,
    87,
    80,
    62,
    18,
    22,
    37,
    56,
    68,
    109,
    103,
    77,
    24,
    35,
    55,
    64,
    81,
    104,
    113,
    92,
    49,
    64,
    78,
    87,
    103,
    121,
    120,
    101,
    72,
    92,
    95,
    98,
    112,
    100,
    103,
    99,
)

DC_BITS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
DC_VALUES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

AC_BITS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125)
AC_VALUES = (
    0x01,
    0x02,
    0x03,
    0x00,
    0x04,
    0x11,
    0x05,
    0x12,
    0x21,
    0x31,
    0x41,
    0x06,
    0x13,
    0x51,
    0x61,
    0x07,
    0x22,
    0x71,
    0x14,
    0x32,
    0x81,
    0x91,
    0xA1,
    0x08,
    0x23,
    0x42,
    0xB1,
    0xC1,
    0x15,
    0x52,
    0xD1,
    0xF0,
    0x24,
    0x33,
    0x62,
    0x72,
    0x82,
    0x09,
    0x0A,
    0x16,
    0x17,
    0x18,
    0x19,
    0x1A,
    0x25,
    0x26,
    0x27,
    0x28,
    0x29,
    0x2A,
    0x34,
    0x35,
    0x36,
    0x37,
    0x38,
    0x39,
    0x3A,
    0x43,
    0x44,
    0x45,
    0x46,
    0x47,
    0x48,
    0x49,
    0x4A,
    0x53,
    0x54,
    0x55,
    0x56,
    0x57,
    0x58,
    0x59,
    0x5A,
    0x63,
    0x64,
    0x65,
    0x66,
    0x67,
    0x68,
    0x69,
    0x6A,
    0x73,
    0x74,
    0x75,
    0x76,
    0x77,
    0x78,
    0x79,
    0x7A,
    0x83,
    0x84,
    0x85,
    0x86,
    0x87,
    0x88,
    0x89,
    0x8A,
    0x92,
    0x93,
    0x94,
    0x95,
    0x96,
    0x97,
    0x98,
    0x99,
    0x9A,
    0xA2,
    0xA3,
    0xA4,
    0xA5,
    0xA6,
    0xA7,
    0xA8,
    0xA9,
    0xAA,
    0xB2,
    0xB3,
    0xB4,
    0xB5,
    0xB6,
    0xB7,
    0xB8,
    0xB9,
    0xBA,
    0xC2,
    0xC3,
    0xC4,
    0xC5,
    0xC6,
    0xC7,
    0xC8,
    0xC9,
    0xCA,
    0xD2,
    0xD3,
    0xD4,
    0xD5,
    0xD6,
    0xD7,
    0xD8,
    0xD9,
    0xDA,
    0xE1,
    0xE2,
    0xE3,
    0xE4,
    0xE5,
    0xE6,
    0xE7,
    0xE8,
    0xE9,
    0xEA,
    0xF1,
    0xF2,
    0xF3,
    0xF4,
    0xF5,
    0xF6,
    0xF7,
    0xF8,
    0xF9,
    0xFA,
)


def _build_huffman(
    bits: Sequence[int],
    values: Sequence[int],
) -> tuple[list[int], list[int]]:
    codes = [0] * 256
    lengths = [0] * 256
    code = 0
    value_index = 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            if value_index >= len(values):
                raise InvalidArgumentError("Invalid Huffman table.")
            symbol = values[value_index] & 0xFF
            value_index += 1
            codes[symbol] = code
            lengths[symbol] = length
            code += 1
        code <<= 1
    return codes, lengths


DC_CODE, DC_LENGTH = _build_huffman(DC_BITS, DC_VALUES)
AC_CODE, AC_LENGTH = _build_huffman(AC_BITS, AC_VALUES)


def _category(value: int) -> int:
    magnitude = abs(value)
    result = 0
    while magnitude > 0:
        result += 1
        magnitude >>= 1
    return result


class _JpegBitWriter:
    def __init__(self, output: bytearray) -> None:
        self._output = output
        self._current = 0
        self._bit_count = 0

    def write(self, value: int, length: int) -> None:
        for bit in range(length - 1, -1, -1):
            self._current = (self._current << 1) | ((value >> bit) & 1)
            self._bit_count += 1
            if self._bit_count == 8:
                self._emit_byte(self._current)
                self._current = 0
                self._bit_count = 0

    def write_magnitude(self, value: int, length: int) -> None:
        if length == 0:
            return
        encoded = value if value >= 0 else (value - 1) & ((1 << length) - 1)
        self.write(encoded, length)

    def finish(self) -> None:
        if self._bit_count > 0:
            padding = 8 - self._bit_count
            self.write((1 << padding) - 1, padding)

    def _emit_byte(self, value: int) -> None:
        byte = value & 0xFF
        self._output.append(byte)
        if byte == 0xFF:
            self._output.append(0x00)


def _write_marker(out: bytearray, marker: int) -> None:
    out.append(0xFF)
    out.append(marker)


def _write_app0(out: bytearray) -> None:
    _write_marker(out, 0xE0)
    out.extend((0, 16))
    out.extend(b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")


def _write_dqt(out: bytearray) -> None:
    _write_marker(out, 0xDB)
    out.extend((0, 67, 0))
    for index in ZIGZAG:
        out.append(QUANTIZATION[index])


def _write_sof0(out: bytearray, width: int, height: int) -> None:
    _write_marker(out, 0xC0)
    out.extend((0, 11, 8))
    out.append((height >> 8) & 0xFF)
    out.append(height & 0xFF)
    out.append((width >> 8) & 0xFF)
    out.append(width & 0xFF)
    out.extend((1, 1, 0x11, 0))


def _write_dht(
    out: bytearray,
    table_info: int,
    bits: Sequence[int],
    values: Sequence[int],
) -> None:
    _write_marker(out, 0xC4)
    length = 3 + 16 + len(values)
    out.append((length >> 8) & 0xFF)
    out.append(length & 0xFF)
    out.append(table_info)
    out.extend(bits)
    out.extend(values)


def _write_sos(out: bytearray) -> None:
    _write_marker(out, 0xDA)
    out.extend((0, 8, 1, 1, 0, 0, 63, 0))


def _encode_block(
    bits: _JpegBitWriter,
    dc_difference: int,
    coefficients: Sequence[int],
) -> None:
    dc_category = _category(dc_difference)
    bits.write(DC_CODE[dc_category], DC_LENGTH[dc_category])
    bits.write_magnitude(dc_difference, dc_category)
    zero_run = 0
    for zigzag_index in range(1, 64):
        value = coefficients[ZIGZAG[zigzag_index]]
        if value == 0:
            zero_run += 1
            continue
        while zero_run >= 16:
            bits.write(AC_CODE[0xF0], AC_LENGTH[0xF0])
            zero_run -= 16
        value_category = _category(value)
        symbol = (zero_run << 4) | value_category
        bits.write(AC_CODE[symbol], AC_LENGTH[symbol])
        bits.write_magnitude(value, value_category)
        zero_run = 0
    if zero_run > 0:
        bits.write(AC_CODE[0x00], AC_LENGTH[0x00])


class JpegEncoder:
    """Encode 8-bit grayscale pixels as a baseline JPEG byte stream."""

    @staticmethod
    def encode(width: int, height: int, pixels: Sequence[int]) -> bytes:
        if width <= 0 or height <= 0 or pixels is None or len(pixels) != width * height:
            raise InvalidArgumentError("Invalid grayscale image dimensions.")
        out = bytearray()
        _write_marker(out, 0xD8)
        _write_app0(out)
        _write_dqt(out)
        _write_sof0(out, width, height)
        _write_dht(out, 0x00, DC_BITS, DC_VALUES)
        _write_dht(out, 0x10, AC_BITS, AC_VALUES)
        _write_sos(out)

        bits = _JpegBitWriter(out)
        block = [0.0] * 64
        coefficients = [0] * 64
        previous_dc = 0
        for block_y in range(0, height, 8):
            for block_x in range(0, width, 8):
                for y in range(8):
                    for x in range(8):
                        px = min(width - 1, block_x + x)
                        py = min(height - 1, block_y + y)
                        block[y * 8 + x] = float((int(pixels[py * width + px]) & 0xFF) - 128)
                transformed = DiscreteCosineTransform.forward_2d(block, 8)
                for natural in range(64):
                    coefficients[natural] = ScalarQuantizer.quantize(
                        transformed[natural],
                        float(QUANTIZATION[natural]),
                    )
                dc = coefficients[0]
                _encode_block(bits, dc - previous_dc, coefficients)
                previous_dc = dc
        bits.finish()
        _write_marker(out, 0xD9)
        return bytes(out)


def encode(width: int, height: int, pixels: Sequence[int]) -> bytes:
    """Encode 8-bit grayscale pixels as baseline JPEG bytes."""

    return JpegEncoder.encode(width, height, pixels)


__all__ = [
    "AC_BITS",
    "AC_VALUES",
    "DC_BITS",
    "DC_VALUES",
    "JpegEncoder",
    "QUANTIZATION",
    "ZIGZAG",
    "encode",
]
