"""RGB/YUV colour format conversions for packed 8-bit RGB byte arrays."""

from __future__ import annotations

import math

from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _clamp_byte(value: int) -> int:
    if value < 0:
        return 0
    if value > 255:
        return 255
    return value


def rgb_to_ycbcr(rgb: BytesLike | None) -> bytes:
    """Convert packed RGB bytes to packed YCbCr bytes."""

    if rgb is None or len(rgb) % 3 != 0:
        raise InvalidArgumentError("RGB data length must be a multiple of 3.")
    raw = bytes(rgb)
    result = bytearray(len(raw))
    for index in range(0, len(raw), 3):
        red = raw[index] & 0xFF
        green = raw[index + 1] & 0xFF
        blue = raw[index + 2] & 0xFF
        y = 0.299 * red + 0.587 * green + 0.114 * blue
        cb = 128.0 - 0.168736 * red - 0.331264 * green + 0.5 * blue
        cr = 128.0 + 0.5 * red - 0.418688 * green - 0.081312 * blue
        result[index] = _clamp_byte(_round_half_up(y))
        result[index + 1] = _clamp_byte(_round_half_up(cb))
        result[index + 2] = _clamp_byte(_round_half_up(cr))
    return bytes(result)


def ycbcr_to_rgb(ycbcr: BytesLike | None) -> bytes:
    """Convert packed YCbCr bytes to packed RGB bytes."""

    if ycbcr is None or len(ycbcr) % 3 != 0:
        raise InvalidArgumentError("YCbCr data length must be a multiple of 3.")
    raw = bytes(ycbcr)
    result = bytearray(len(raw))
    for index in range(0, len(raw), 3):
        y = float(raw[index] & 0xFF)
        cb = float(raw[index + 1] & 0xFF) - 128.0
        cr = float(raw[index + 2] & 0xFF) - 128.0
        red = y + 1.402 * cr
        green = y - 0.344136 * cb - 0.714136 * cr
        blue = y + 1.772 * cb
        result[index] = _clamp_byte(_round_half_up(red))
        result[index + 1] = _clamp_byte(_round_half_up(green))
        result[index + 2] = _clamp_byte(_round_half_up(blue))
    return bytes(result)


def rgb_to_grayscale(rgb: BytesLike | None) -> bytes:
    """Convert packed RGB bytes to one luma byte per pixel."""

    if rgb is None or len(rgb) % 3 != 0:
        raise InvalidArgumentError("RGB data length must be a multiple of 3.")
    raw = bytes(rgb)
    gray = bytearray(len(raw) // 3)
    for pixel in range(len(gray)):
        red = raw[pixel * 3] & 0xFF
        green = raw[pixel * 3 + 1] & 0xFF
        blue = raw[pixel * 3 + 2] & 0xFF
        gray[pixel] = _clamp_byte(_round_half_up(0.299 * red + 0.587 * green + 0.114 * blue))
    return bytes(gray)


__all__ = ["rgb_to_grayscale", "rgb_to_ycbcr", "ycbcr_to_rgb"]
