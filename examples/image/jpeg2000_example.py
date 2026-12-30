"""Runs the simplified JPEG 2000-style wavelet image encoder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from examples.example_metrics import psnr as image_psnr
from examples.image.jpeg2000_encoder import Jpeg2000Encoder
from examples.image.jpeg_encoding_example import sample_grayscale


@dataclass(frozen=True)
class Jpeg2000Summary:
    """Summary of encoding and decoding the synthetic wavelet image."""

    width: int
    height: int
    encoded_bytes: int
    raw_bytes: int
    psnr: float


def psnr(original: Sequence[int], reconstructed: Sequence[int]) -> float:
    """Return the image PSNR in decibels."""

    return image_psnr(original, reconstructed)


class Jpeg2000Example:
    """Run the synthetic JPEG 2000-style wavelet image demo."""

    psnr = staticmethod(psnr)

    @staticmethod
    def run() -> Jpeg2000Summary:
        width = 64
        height = 48
        pixels = sample_grayscale(width, height)
        encoded = Jpeg2000Encoder.encode(width, height, pixels, 3, 6.0)
        decoded = Jpeg2000Encoder.decode(encoded)
        return Jpeg2000Summary(
            width=width,
            height=height,
            encoded_bytes=len(encoded),
            raw_bytes=len(pixels),
            psnr=psnr(pixels, decoded),
        )


run = Jpeg2000Example.run

__all__ = ["Jpeg2000Example", "Jpeg2000Summary", "psnr", "run"]
