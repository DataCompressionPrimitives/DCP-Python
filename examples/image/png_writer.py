"""Minimal 8-bit RGB PNG writer for PNG decoding examples and tests."""

from __future__ import annotations

import zlib
from collections.abc import Sequence

from dcp.entities.specialized import PredictiveFilter
from dcp.errors import InvalidArgumentError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _write_chunk(png: bytearray, chunk_type: bytes, data: bytes) -> None:
    png.extend(len(data).to_bytes(4, "big", signed=False))
    png.extend(chunk_type)
    png.extend(data)
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    png.extend(crc.to_bytes(4, "big", signed=False))


class PngWriter:
    """Write minimal non-interlaced 8-bit RGB PNG files."""

    @staticmethod
    def write_rgb(
        width: int,
        height: int,
        rgb: Sequence[int],
        row_filters: Sequence[int] | None = None,
    ) -> bytes:
        if width <= 0 or height <= 0 or rgb is None or len(rgb) != width * height:
            raise InvalidArgumentError("Invalid RGB image dimensions.")

        png = bytearray(_SIGNATURE)
        ihdr = bytearray()
        ihdr.extend(width.to_bytes(4, "big", signed=False))
        ihdr.extend(height.to_bytes(4, "big", signed=False))
        ihdr.extend((8, 2, 0, 0, 0))
        _write_chunk(png, b"IHDR", bytes(ihdr))

        raw = bytearray(height * (1 + width * 3))
        raw_position = 0
        for y in range(height):
            filter_type = 0 if not row_filters else int(row_filters[y % len(row_filters)])
            raw[raw_position] = filter_type & 0xFF
            raw_position += 1
            for x in range(width):
                pixel = int(rgb[y * width + x])
                r = (pixel >> 16) & 0xFF
                g = (pixel >> 8) & 0xFF
                b = pixel & 0xFF
                left = int(rgb[y * width + x - 1]) if x > 0 else 0
                up = int(rgb[(y - 1) * width + x]) if y > 0 else 0
                up_left = int(rgb[(y - 1) * width + x - 1]) if x > 0 and y > 0 else 0
                left_r, left_g, left_b = (left >> 16) & 0xFF, (left >> 8) & 0xFF, left & 0xFF
                up_r, up_g, up_b = (up >> 16) & 0xFF, (up >> 8) & 0xFF, up & 0xFF
                up_left_r = (up_left >> 16) & 0xFF
                up_left_g = (up_left >> 8) & 0xFF
                up_left_b = up_left & 0xFF
                raw[raw_position] = PredictiveFilter.encode(filter_type, r, left_r, up_r, up_left_r)
                raw[raw_position + 1] = PredictiveFilter.encode(filter_type, g, left_g, up_g, up_left_g)
                raw[raw_position + 2] = PredictiveFilter.encode(filter_type, b, left_b, up_b, up_left_b)
                raw_position += 3

        _write_chunk(png, b"IDAT", zlib.compress(bytes(raw)))
        _write_chunk(png, b"IEND", b"")
        return bytes(png)


def write_rgb(
    width: int,
    height: int,
    rgb: Sequence[int],
    row_filters: Sequence[int] | None = None,
) -> bytes:
    """Write an 8-bit RGB image as PNG bytes."""

    return PngWriter.write_rgb(width, height, rgb, row_filters)


__all__ = ["PngWriter", "write_rgb"]
