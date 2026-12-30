"""Runs the simplified VVC-style intra frame codec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from examples.example_metrics import psnr as image_psnr
from examples.image.jpeg_encoding_example import sample_grayscale
from examples.video.vvc_frame_codec import VvcFrameCodec


@dataclass(frozen=True)
class VvcFrameSummary:
    """Summary of encoding and decoding the synthetic VVC-style intra frame."""

    width: int
    height: int
    encoded_bytes: int
    raw_bytes: int
    psnr: float


def psnr(original: Sequence[int], reconstructed: Sequence[int]) -> float:
    """Return the image PSNR in decibels."""

    return image_psnr(original, reconstructed)


class VvcFrameExample:
    """Run the synthetic VVC-style intra frame demo."""

    psnr = staticmethod(psnr)

    @staticmethod
    def run() -> VvcFrameSummary:
        width = 64
        height = 48
        pixels = sample_grayscale(width, height)
        encoded = VvcFrameCodec.encode(width, height, pixels, 6.0)
        decoded = VvcFrameCodec.decode(encoded)
        return VvcFrameSummary(
            width=width,
            height=height,
            encoded_bytes=len(encoded),
            raw_bytes=len(pixels),
            psnr=psnr(pixels, decoded),
        )


run = VvcFrameExample.run

__all__ = ["VvcFrameExample", "VvcFrameSummary", "psnr", "run"]
