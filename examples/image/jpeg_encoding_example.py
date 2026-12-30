"""Encodes a grayscale test image as a baseline JPEG."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.errors import InvalidArgumentError
from examples.image.jpeg_encoder import JpegEncoder


@dataclass(frozen=True)
class JpegEncodingSummary:
    """Summary of encoding the synthetic grayscale test image."""

    width: int
    height: int
    jpeg_bytes: int
    raw_bytes: int


def sample_grayscale(width: int, height: int) -> list[int]:
    """Synthesize a grayscale gradient with a bright circle in the center."""

    if width <= 0 or height <= 0:
        raise InvalidArgumentError("Invalid grayscale image dimensions.")
    pixels = [0] * (width * height)
    for y in range(height):
        for x in range(width):
            dx = x - width // 2
            dy = y - height // 2
            circle = 80 if dx * dx + dy * dy < 64 else 0
            value = 60 + (x * 160) // width + (y * 60) // height + circle
            pixels[y * width + x] = max(0, min(255, value))
    return pixels


class JpegEncodingExample:
    """Run the synthetic baseline JPEG encoding demo."""

    sample_grayscale = staticmethod(sample_grayscale)

    @staticmethod
    def run() -> JpegEncodingSummary:
        width = 64
        height = 48
        pixels = sample_grayscale(width, height)
        jpeg = JpegEncoder.encode(width, height, pixels)
        return JpegEncodingSummary(
            width=width,
            height=height,
            jpeg_bytes=len(jpeg),
            raw_bytes=len(pixels),
        )


run = JpegEncodingExample.run

__all__ = [
    "JpegEncodingExample",
    "JpegEncodingSummary",
    "run",
    "sample_grayscale",
]
