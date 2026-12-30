"""Decodes a real PNG image exercising all PNG scanline filters."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.errors import InvalidArgumentError
from examples.image.png_decoder import PngDecoder
from examples.image.png_writer import PngWriter


@dataclass(frozen=True)
class PngDecodingSummary:
    """Summary of the PNG encode/decode example."""

    width: int
    height: int
    png_bytes: int
    pixels_match: bool


def sample_image(width: int, height: int) -> list[int]:
    """Synthesize an RGB test image with a red/green/blue gradient."""

    if width <= 0 or height <= 0:
        raise InvalidArgumentError("Invalid RGB image dimensions.")
    pixels = [0] * (width * height)
    x_scale = max(1, width - 1)
    y_scale = max(1, height - 1)
    diagonal_scale = max(1, width + height - 2)
    for y in range(height):
        for x in range(width):
            r = (x * 255) // x_scale
            g = (y * 255) // y_scale
            b = ((x + y) * 255) // diagonal_scale
            pixels[y * width + x] = (r << 16) | (g << 8) | b
    return pixels


class PngDecodingExample:
    """Run the synthetic PNG round trip."""

    sample_image = staticmethod(sample_image)

    @staticmethod
    def run() -> PngDecodingSummary:
        width = 16
        height = 12
        pixels = sample_image(width, height)
        png = PngWriter.write_rgb(width, height, pixels, [0, 1, 2, 3, 4])
        decoded = PngDecoder.decode(png)
        pixels_match = decoded.width == width and decoded.height == height
        for index in range(len(pixels)):
            if not pixels_match:
                break
            pixels_match = (decoded.argb[index] & 0xFFFFFF) == pixels[index]
        return PngDecodingSummary(
            width=decoded.width,
            height=decoded.height,
            png_bytes=len(png),
            pixels_match=pixels_match,
        )


run = PngDecodingExample.run

__all__ = [
    "PngDecodingExample",
    "PngDecodingSummary",
    "run",
    "sample_image",
]
