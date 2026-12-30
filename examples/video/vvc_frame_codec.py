"""Simplified VVC-style intra frame codec using DCP primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.entities.codes import RangeCodec
from dcp.entities.lossy import ScalarQuantizer
from dcp.entities.primitives import Decimal, UnsignedInteger
from dcp.entities.signal import DiscreteCosineTransform
from dcp.entities.specialized.intra_predictor import MODE_COUNT
from dcp.entities.specialized.intra_predictor import predict as intra_predict
from dcp.entities.specialized.loop_filter import deblock
from dcp.entities.specialized.quadtree import Block, partition
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.example_streams import decode as decode_stream
from examples.example_streams import encode as encode_stream
from examples.example_streams import read_varint, write_varint

MAGIC = b"DCPVVC\x01"
MINIMUM_BLOCK = 4
MAXIMUM_BLOCK = 16
LOOP_FILTER_THRESHOLD = 8


def _pad(size: int) -> int:
    return ((size + MAXIMUM_BLOCK - 1) // MAXIMUM_BLOCK) * MAXIMUM_BLOCK


def _pad_frame(
    width: int,
    height: int,
    pixels: Sequence[int],
    padded_width: int,
    padded_height: int,
) -> list[int]:
    result = [0] * (padded_width * padded_height)
    for y in range(padded_height):
        for x in range(padded_width):
            result[y * padded_width + x] = int(pixels[min(height - 1, y) * width + min(width - 1, x)])
    return result


def _block_variance(frame: Sequence[int], width: int, block: Block) -> float:
    total = 0.0
    sum_squares = 0.0
    count = float(block.size * block.size)
    for row in range(block.size):
        for column in range(block.size):
            value = float(frame[(block.y + row) * width + block.x + column])
            total += value
            sum_squares += value * value
    mean = total / count
    return sum_squares / count - mean * mean


def _reconstruct_block(
    reconstructed: list[int],
    width: int,
    height: int,
    block: Block,
    mode: int,
    quantized: Sequence[int],
    quantization_step: float,
) -> None:
    prediction = intra_predict(
        reconstructed,
        width,
        height,
        block.x,
        block.y,
        block.size,
        mode,
        128,
    )
    coefficients = ScalarQuantizer.dequantize(quantized, quantization_step)
    if not isinstance(coefficients, list):
        raise InvalidStateError("Unexpected scalar quantizer result.")
    residual = DiscreteCosineTransform.inverse_2d(coefficients, block.size)
    for row in range(block.size):
        for column in range(block.size):
            index = row * block.size + column
            value = math.floor(prediction[index] + residual[index] + 0.5)
            reconstructed[(block.y + row) * width + block.x + column] = max(0, min(255, value))


def _read_length(input_stream: ByteArrayBitInputStream) -> int:
    value = UnsignedInteger.read_from(input_stream, 32).value
    if value > 0x7FFFFFFF:
        raise InvalidArgumentError("Invalid VVC example dimensions.")
    return value


class VvcFrameCodec:
    """Encode and decode a simplified VVC-style intra frame stream."""

    @staticmethod
    def encode(
        width: int,
        height: int,
        pixels: Sequence[int],
        quantization_step: float,
    ) -> bytes:
        if width <= 0 or height <= 0 or pixels is None or len(pixels) != width * height:
            raise InvalidArgumentError("Invalid VVC example image dimensions.")
        if not (quantization_step > 0.0) or math.isinf(quantization_step):
            raise InvalidArgumentError("Quantization step must be positive and finite.")

        padded_width = _pad(width)
        padded_height = _pad(height)
        original = _pad_frame(width, height, pixels, padded_width, padded_height)
        reconstructed = [128] * (padded_width * padded_height)

        def should_split(block: Block) -> bool:
            return _block_variance(original, padded_width, block) > 120.0

        blocks = partition(
            padded_width,
            padded_height,
            MINIMUM_BLOCK,
            MAXIMUM_BLOCK,
            should_split,
        )
        varints = bytearray()
        write_varint(varints, len(blocks))
        for block in blocks:
            best_mode = 0
            best_sad: int | None = None
            for mode in range(MODE_COUNT):
                prediction = intra_predict(
                    reconstructed,
                    padded_width,
                    padded_height,
                    block.x,
                    block.y,
                    block.size,
                    mode,
                    128,
                )
                sad = 0
                for row in range(block.size):
                    for column in range(block.size):
                        target = original[(block.y + row) * padded_width + block.x + column]
                        sad += abs(target - prediction[row * block.size + column])
                if best_sad is None or sad < best_sad:
                    best_sad = sad
                    best_mode = mode
            prediction = intra_predict(
                reconstructed,
                padded_width,
                padded_height,
                block.x,
                block.y,
                block.size,
                best_mode,
                128,
            )
            residual = [0.0] * (block.size * block.size)
            for row in range(block.size):
                for column in range(block.size):
                    target = original[(block.y + row) * padded_width + block.x + column]
                    predicted = prediction[row * block.size + column]
                    residual[row * block.size + column] = float(target - predicted)
            transformed = DiscreteCosineTransform.forward_2d(residual, block.size)
            quantized = ScalarQuantizer.quantize(transformed, quantization_step)
            if not isinstance(quantized, list):
                raise InvalidStateError("Unexpected scalar quantizer result.")
            write_varint(varints, block.x)
            write_varint(varints, block.y)
            write_varint(varints, block.size)
            write_varint(varints, best_mode)
            for coefficient in quantized:
                write_varint(varints, coefficient)
            _reconstruct_block(
                reconstructed,
                padded_width,
                padded_height,
                block,
                best_mode,
                quantized,
                quantization_step,
            )

        varint_data = bytes(varints)
        compressed = encode_stream(RangeCodec(), varint_data)
        output = ByteArrayBitOutputStream()
        output.write_bytes(MAGIC)
        UnsignedInteger(width, 16).write_to(output)
        UnsignedInteger(height, 16).write_to(output)
        Decimal(quantization_step).write_to(output)
        UnsignedInteger(len(varint_data), 32).write_to(output)
        UnsignedInteger(len(compressed), 32).write_to(output)
        output.write_bytes(compressed)
        return output.to_bytes()

    @staticmethod
    def decode(encoded: bytes) -> list[int]:
        if encoded is None or len(encoded) < len(MAGIC):
            raise InvalidArgumentError("Invalid VVC example stream.")
        input_stream = ByteArrayBitInputStream(encoded)
        try:
            magic = input_stream.read_bytes(len(MAGIC))
            if magic != MAGIC:
                raise InvalidArgumentError("Invalid VVC example stream.")
            width = UnsignedInteger.read_from(input_stream, 16).value
            height = UnsignedInteger.read_from(input_stream, 16).value
            quantization_step = Decimal.read_from(input_stream).double_value()
            varint_length = _read_length(input_stream)
            compressed_length = _read_length(input_stream)
            if width <= 0 or height <= 0:
                raise InvalidArgumentError("Invalid VVC example dimensions.")
            if compressed_length > input_stream.available:
                raise InvalidArgumentError("Invalid VVC example dimensions.")
            compressed = input_stream.read_bytes(compressed_length)
            varint_data = decode_stream(RangeCodec(), compressed, varint_length)
            padded_width = _pad(width)
            padded_height = _pad(height)
            reconstructed = [128] * (padded_width * padded_height)
            position = 0
            block_count, position = read_varint(varint_data, position)
            if block_count < 0:
                raise InvalidArgumentError("Invalid VVC example block count.")
            for _block_index in range(block_count):
                x, position = read_varint(varint_data, position)
                y, position = read_varint(varint_data, position)
                size, position = read_varint(varint_data, position)
                mode, position = read_varint(varint_data, position)
                if size <= 0:
                    raise InvalidArgumentError("Invalid VVC example block size.")
                quantized = [0] * (size * size)
                for coefficient in range(len(quantized)):
                    quantized[coefficient], position = read_varint(varint_data, position)
                _reconstruct_block(
                    reconstructed,
                    padded_width,
                    padded_height,
                    Block(x, y, size),
                    mode,
                    quantized,
                    quantization_step,
                )
            deblock(
                reconstructed,
                padded_width,
                padded_height,
                MINIMUM_BLOCK,
                LOOP_FILTER_THRESHOLD,
            )
            pixels = [0] * (width * height)
            for y in range(height):
                source = y * padded_width
                pixels[y * width : (y + 1) * width] = reconstructed[source : source + width]
            return pixels
        except InvalidStateError as exception:
            raise InvalidArgumentError("Invalid VVC example stream.") from exception


def encode(
    width: int,
    height: int,
    pixels: Sequence[int],
    quantization_step: float,
) -> bytes:
    """Encode grayscale pixels as a simplified VVC-style intra frame stream."""

    return VvcFrameCodec.encode(width, height, pixels, quantization_step)


def decode(encoded: bytes) -> list[int]:
    """Decode a simplified VVC-style intra frame stream to grayscale pixels."""

    return VvcFrameCodec.decode(encoded)


__all__ = [
    "LOOP_FILTER_THRESHOLD",
    "MAGIC",
    "MAXIMUM_BLOCK",
    "MINIMUM_BLOCK",
    "VvcFrameCodec",
    "decode",
    "encode",
]
