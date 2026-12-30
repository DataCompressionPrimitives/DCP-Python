"""Minimal real PNG decoder for non-interlaced 8-bit grayscale, RGB and RGBA images."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

from dcp.entities.specialized import PredictiveFilter
from dcp.errors import InvalidArgumentError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class Image:
    """Decoded PNG image with 32-bit ARGB pixels."""

    width: int
    height: int
    argb: list[int]


def _read_int(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "big", signed=True)


def _inflate(compressed: bytes, expected_size: int) -> bytes:
    try:
        inflated = zlib.decompress(compressed)
    except zlib.error as exception:
        raise InvalidArgumentError("Invalid PNG DEFLATE stream.") from exception
    if len(inflated) != expected_size:
        raise InvalidArgumentError("PNG inflated size mismatch.")
    return inflated


class PngDecoder:
    """Decode a minimal PNG byte stream into ARGB pixels."""

    @staticmethod
    def decode(png: bytes) -> Image:
        if png is None or len(png) < 8:
            raise InvalidArgumentError("PNG data is too short.")
        if png[:8] != _SIGNATURE:
            raise InvalidArgumentError("Invalid PNG signature.")

        width = 0
        height = 0
        color_type = -1
        idat = bytearray()
        position = 8
        while position + 12 <= len(png):
            length = _read_int(png, position)
            if length < 0 or position + 12 + length > len(png):
                raise InvalidArgumentError("PNG chunk length out of range.")
            chunk_type = png[position + 4 : position + 8]
            data_start = position + 8
            if chunk_type == b"IHDR":
                if length != 13:
                    raise InvalidArgumentError("Invalid IHDR length.")
                width = _read_int(png, data_start)
                height = _read_int(png, data_start + 4)
                bit_depth = png[data_start + 8]
                color_type = png[data_start + 9]
                compression = png[data_start + 10]
                filter_method = png[data_start + 11]
                interlace = png[data_start + 12]
                if (
                    width <= 0
                    or height <= 0
                    or bit_depth != 8
                    or compression != 0
                    or filter_method != 0
                    or interlace != 0
                ):
                    raise InvalidArgumentError("Unsupported PNG header.")
                if color_type not in (0, 2, 6):
                    raise InvalidArgumentError(f"Unsupported PNG color type: {color_type}")
            elif chunk_type == b"IDAT":
                idat.extend(png[data_start : data_start + length])
            elif chunk_type == b"IEND":
                break
            stored_crc = int.from_bytes(
                png[data_start + length : data_start + length + 4],
                "big",
                signed=False,
            )
            computed_crc = zlib.crc32(png[position + 4 : data_start + length]) & 0xFFFFFFFF
            if computed_crc != stored_crc:
                raise InvalidArgumentError("PNG chunk CRC mismatch.")
            position += 12 + length

        if width == 0 or height == 0:
            raise InvalidArgumentError("PNG missing IHDR.")
        channels = 1 if color_type == 0 else 3 if color_type == 2 else 4
        scanline_bytes = width * channels
        inflated = _inflate(bytes(idat), height * (scanline_bytes + 1))
        pixels = bytearray(height * scanline_bytes)
        for y in range(height):
            source = y * (scanline_bytes + 1)
            filter_type = inflated[source]
            row_start = y * scanline_bytes
            for x in range(scanline_bytes):
                value = inflated[source + 1 + x]
                left = pixels[row_start + x - channels] if x >= channels else 0
                up = pixels[row_start - scanline_bytes + x] if y > 0 else 0
                up_left = pixels[row_start - scanline_bytes + x - channels] if x >= channels and y > 0 else 0
                try:
                    pixels[row_start + x] = PredictiveFilter.decode(filter_type, value, left, up, up_left)
                except InvalidArgumentError as exception:
                    raise InvalidArgumentError(f"Unsupported PNG scanline filter: {filter_type}") from exception

        argb = [0] * (width * height)
        for index in range(len(argb)):
            if channels == 1:
                gray = pixels[index]
                argb[index] = 0xFF000000 | (gray << 16) | (gray << 8) | gray
            elif channels == 3:
                p = index * 3
                argb[index] = 0xFF000000 | (pixels[p] << 16) | (pixels[p + 1] << 8) | pixels[p + 2]
            else:
                p = index * 4
                argb[index] = (pixels[p + 3] << 24) | (pixels[p] << 16) | (pixels[p + 1] << 8) | pixels[p + 2]
        return Image(width=width, height=height, argb=argb)


PngImage = Image


def decode(png: bytes) -> Image:
    """Decode a PNG byte stream into an ARGB image."""

    return PngDecoder.decode(png)


__all__ = ["Image", "PngDecoder", "PngImage", "decode"]
