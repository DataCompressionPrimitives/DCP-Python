"""Grayscale image compression using an adaptive LVQ codebook scheme."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.primitives import UnsignedInteger
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.example_metrics import psnr as image_psnr


@dataclass(frozen=True)
class LvqImageSummary:
    """Summary of the LVQ image compression demo."""

    width: int
    height: int
    encoded_bytes: int
    raw_bytes: int
    psnr: float


def sample_image(width: int, height: int) -> list[int]:
    """Synthesize a grayscale gradient with a bright ring."""

    if width <= 0 or height <= 0:
        raise InvalidArgumentError("Invalid grayscale image dimensions.")
    pixels = [0] * (width * height)
    for y in range(height):
        for x in range(width):
            dx = x - width // 2
            dy = y - height // 2
            ring = 90 if abs(dx * dx + dy * dy - 100) < 40 else 0
            value = 30 + (x * 120) // width + (y * 80) // height + ring
            pixels[y * width + x] = max(0, min(255, value))
    return pixels


def _distance(first: Sequence[float], second: Sequence[float]) -> float:
    total = 0.0
    for index in range(len(first)):
        difference = first[index] - second[index]
        total += difference * difference
    return math.sqrt(total)


def _nearest_code(block: Sequence[float], codebook: Sequence[Sequence[float]]) -> int:
    winner = 0
    best_distance = _distance(block, codebook[0])
    for code in range(1, len(codebook)):
        candidate = _distance(block, codebook[code])
        if candidate < best_distance:
            best_distance = candidate
            winner = code
    return winner


def _bits_per_index(code_count: int) -> int:
    return 1 if code_count <= 1 else (code_count - 1).bit_length()


def _clamp(value: float) -> int:
    return max(0, min(255, math.floor(value + 0.5)))


class LvqImageExample:
    """Adaptive learning-vector-quantization grayscale image codec."""

    sample_image = staticmethod(sample_image)

    @staticmethod
    def encode(
        width: int,
        height: int,
        pixels: Sequence[int],
        block_size: int,
        code_count: int,
        passes: int,
    ) -> bytes:
        if width <= 0 or height <= 0 or block_size <= 0 or width % block_size != 0 or height % block_size != 0:
            raise InvalidArgumentError("Image dimensions must be multiples of block size.")
        if pixels is None or len(pixels) != width * height:
            raise InvalidArgumentError("Invalid LVQ image pixels.")
        blocks_h = height // block_size
        blocks_w = width // block_size
        block_count = blocks_h * blocks_w
        dimension = block_size * block_size
        if code_count < 1 or code_count > 256 or block_count < 1:
            raise InvalidArgumentError("Invalid LVQ parameters.")

        blocks = [[0.0] * dimension for _ in range(block_count)]
        for by in range(blocks_h):
            for bx in range(blocks_w):
                block_index = by * blocks_w + bx
                for y in range(block_size):
                    for x in range(block_size):
                        blocks[block_index][y * block_size + x] = float(
                            pixels[(by * block_size + y) * width + bx * block_size + x]
                        )

        actual_codes = min(code_count, block_count)
        codebook = [[0.0] * dimension for _ in range(actual_codes)]
        for code in range(actual_codes):
            sample = (code * block_count) // actual_codes
            codebook[code] = list(blocks[sample])

        learning_rate = 0.15
        for _pass in range(max(0, passes)):
            for block in blocks:
                winner = _nearest_code(block, codebook)
                weights = codebook[winner]
                for dim in range(dimension):
                    difference = block[dim] - weights[dim]
                    weights[dim] += learning_rate * difference / (1.0 + 0.5 * abs(difference) / 255.0)

        bits_per_index = _bits_per_index(actual_codes)
        output = ByteArrayBitOutputStream()
        UnsignedInteger(width, 16).write_to(output)
        UnsignedInteger(height, 16).write_to(output)
        UnsignedInteger(block_size, 8).write_to(output)
        UnsignedInteger(actual_codes, 8).write_to(output)
        for vector in codebook:
            for value in vector:
                UnsignedInteger(_clamp(value), 8).write_to(output)
        for block in blocks:
            winner = _nearest_code(block, codebook)
            UnsignedInteger(winner, bits_per_index).write_to(output)
        return output.to_bytes()

    @staticmethod
    def decode(encoded: bytes) -> list[int]:
        if encoded is None:
            raise InvalidArgumentError("Invalid LVQ header.")
        input_stream = ByteArrayBitInputStream(encoded)
        try:
            width = UnsignedInteger.read_from(input_stream, 16).value
            height = UnsignedInteger.read_from(input_stream, 16).value
            block_size = UnsignedInteger.read_from(input_stream, 8).value
            code_count = UnsignedInteger.read_from(input_stream, 8).value
        except InvalidStateError as exception:
            raise InvalidArgumentError("Invalid LVQ header.") from exception
        if (
            code_count < 1
            or block_size < 1
            or width <= 0
            or height <= 0
            or width % block_size != 0
            or height % block_size != 0
        ):
            raise InvalidArgumentError("Invalid LVQ header.")
        dimension = block_size * block_size
        try:
            codebook = [
                [float(UnsignedInteger.read_from(input_stream, 8).value) for _ in range(dimension)]
                for _ in range(code_count)
            ]
        except InvalidStateError as exception:
            raise InvalidArgumentError("Truncated LVQ stream.") from exception
        bits_per_index = _bits_per_index(code_count)
        blocks_w = width // block_size
        blocks_h = height // block_size
        pixels = [0] * (width * height)
        try:
            for by in range(blocks_h):
                for bx in range(blocks_w):
                    code = UnsignedInteger.read_from(input_stream, bits_per_index).value
                    if code >= code_count:
                        raise InvalidArgumentError("LVQ index out of range.")
                    vector = codebook[code]
                    for y in range(block_size):
                        for x in range(block_size):
                            pixels[(by * block_size + y) * width + bx * block_size + x] = int(
                                math.floor(vector[y * block_size + x] + 0.5)
                            )
        except InvalidStateError as exception:
            raise InvalidArgumentError("Truncated LVQ stream.") from exception
        return pixels

    @staticmethod
    def psnr(original: Sequence[int], reconstructed: Sequence[int]) -> float:
        return image_psnr(original, reconstructed)

    @staticmethod
    def run() -> LvqImageSummary:
        width = 64
        height = 48
        pixels = sample_image(width, height)
        encoded = LvqImageExample.encode(width, height, pixels, 4, 32, 4)
        decoded = LvqImageExample.decode(encoded)
        return LvqImageSummary(
            width=width,
            height=height,
            encoded_bytes=len(encoded),
            raw_bytes=len(pixels),
            psnr=LvqImageExample.psnr(pixels, decoded),
        )


encode = LvqImageExample.encode
decode = LvqImageExample.decode
psnr = LvqImageExample.psnr
run = LvqImageExample.run

__all__ = [
    "LvqImageExample",
    "LvqImageSummary",
    "decode",
    "encode",
    "psnr",
    "run",
    "sample_image",
]
