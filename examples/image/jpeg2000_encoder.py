"""Simplified JPEG 2000-style grayscale image codec using DCP wavelet primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.entities.codes import RangeCodec
from dcp.entities.lossy import ScalarQuantizer
from dcp.entities.primitives import Decimal, UnsignedInteger
from dcp.entities.signal import DiscreteWaveletTransform
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.example_streams import decode as decode_stream
from examples.example_streams import encode as encode_stream
from examples.example_streams import from_varints, to_varints

MAGIC = b"DCPJ2K\x01"


def _pad(size: int, levels: int) -> int:
    multiple = 1 << levels
    return ((size + multiple - 1) // multiple) * multiple


def _forward_levels(data: list[float], width: int, height: int, levels: int) -> None:
    if levels == 0:
        return
    _forward_2d(data, width, height)
    half_width = width // 2
    half_height = height // 2
    approximation = [0.0] * (half_width * half_height)
    for y in range(half_height):
        approximation[y * half_width : (y + 1) * half_width] = data[y * width : y * width + half_width]
    _forward_levels(approximation, half_width, half_height, levels - 1)
    for y in range(half_height):
        data[y * width : y * width + half_width] = approximation[y * half_width : (y + 1) * half_width]


def _inverse_levels(data: list[float], width: int, height: int, levels: int) -> None:
    if levels == 0:
        return
    half_width = width // 2
    half_height = height // 2
    approximation = [0.0] * (half_width * half_height)
    for y in range(half_height):
        approximation[y * half_width : (y + 1) * half_width] = data[y * width : y * width + half_width]
    _inverse_levels(approximation, half_width, half_height, levels - 1)
    for y in range(half_height):
        data[y * width : y * width + half_width] = approximation[y * half_width : (y + 1) * half_width]
    _inverse_2d(data, width, height)


def _forward_2d(data: list[float], width: int, height: int) -> None:
    for y in range(height):
        row = data[y * width : (y + 1) * width]
        data[y * width : (y + 1) * width] = DiscreteWaveletTransform.lift97_forward(row)
    for x in range(width):
        column = [data[y * width + x] for y in range(height)]
        transformed = DiscreteWaveletTransform.lift97_forward(column)
        for y in range(height):
            data[y * width + x] = transformed[y]


def _inverse_2d(data: list[float], width: int, height: int) -> None:
    for x in range(width):
        column = [data[y * width + x] for y in range(height)]
        inverse = DiscreteWaveletTransform.lift97_inverse(column)
        for y in range(height):
            data[y * width + x] = inverse[y]
    for y in range(height):
        row = data[y * width : (y + 1) * width]
        data[y * width : (y + 1) * width] = DiscreteWaveletTransform.lift97_inverse(row)


def _read_payload_length(input_stream: ByteArrayBitInputStream) -> int:
    value = UnsignedInteger.read_from(input_stream, 32).value
    if value > 0x7FFFFFFF:
        raise InvalidArgumentError("Invalid JPEG 2000 example header.")
    return value


def _clamp_pixel(value: float) -> int:
    return max(0, min(255, math.floor(value + 0.5)))


class Jpeg2000Encoder:
    """Encode and decode a simplified grayscale wavelet image stream."""

    @staticmethod
    def encode(
        width: int,
        height: int,
        pixels: Sequence[int],
        levels: int,
        quantization_step: float,
    ) -> bytes:
        if width <= 0 or height <= 0 or pixels is None or len(pixels) != width * height:
            raise InvalidArgumentError("Invalid grayscale image dimensions.")
        if levels < 1 or levels > 4:
            raise InvalidArgumentError("Wavelet levels must be in range 1-4.")
        padded_width = _pad(width, levels)
        padded_height = _pad(height, levels)
        coefficients = [0.0] * (padded_width * padded_height)
        for y in range(padded_height):
            for x in range(padded_width):
                coefficients[y * padded_width + x] = float(
                    int(pixels[min(height - 1, y) * width + min(width - 1, x)]) & 0xFF
                )
        _forward_levels(coefficients, padded_width, padded_height, levels)
        quantized = ScalarQuantizer.quantize(coefficients, quantization_step)
        if not isinstance(quantized, list):
            raise InvalidStateError("Unexpected scalar quantizer result.")
        varints = to_varints(quantized)
        compressed = encode_stream(RangeCodec(), varints)

        output = ByteArrayBitOutputStream()
        output.write_bytes(MAGIC)
        UnsignedInteger(width, 16).write_to(output)
        UnsignedInteger(height, 16).write_to(output)
        UnsignedInteger(levels, 8).write_to(output)
        Decimal(quantization_step).write_to(output)
        UnsignedInteger(len(varints), 32).write_to(output)
        UnsignedInteger(len(compressed), 32).write_to(output)
        output.write_bytes(compressed)
        return output.to_bytes()

    @staticmethod
    def decode(encoded: bytes) -> list[int]:
        if encoded is None or len(encoded) < len(MAGIC):
            raise InvalidArgumentError("Invalid JPEG 2000 example stream.")
        input_stream = ByteArrayBitInputStream(encoded)
        try:
            magic = input_stream.read_bytes(len(MAGIC))
            if magic != MAGIC:
                raise InvalidArgumentError("Invalid JPEG 2000 example stream.")
            width = UnsignedInteger.read_from(input_stream, 16).value
            height = UnsignedInteger.read_from(input_stream, 16).value
            levels = UnsignedInteger.read_from(input_stream, 8).value
            step = Decimal.read_from(input_stream).double_value()
            varint_length = _read_payload_length(input_stream)
            compressed_length = _read_payload_length(input_stream)
            if width < 1 or height < 1 or levels < 1 or levels > 4:
                raise InvalidArgumentError("Invalid JPEG 2000 example header.")
            if compressed_length > input_stream.available:
                raise InvalidArgumentError("Invalid JPEG 2000 example header.")
            compressed = input_stream.read_bytes(compressed_length)
            varints = decode_stream(RangeCodec(), compressed, varint_length)
            padded_width = _pad(width, levels)
            padded_height = _pad(height, levels)
            quantized = from_varints(varints, padded_width * padded_height)
            coefficients = ScalarQuantizer.dequantize(quantized, step)
            if not isinstance(coefficients, list):
                raise InvalidStateError("Unexpected scalar quantizer result.")
            _inverse_levels(coefficients, padded_width, padded_height, levels)
            pixels = [0] * (width * height)
            for y in range(height):
                for x in range(width):
                    pixels[y * width + x] = _clamp_pixel(coefficients[y * padded_width + x])
            return pixels
        except InvalidStateError as exception:
            raise InvalidArgumentError("Invalid JPEG 2000 example stream.") from exception


def encode(
    width: int,
    height: int,
    pixels: Sequence[int],
    levels: int,
    quantization_step: float,
) -> bytes:
    """Encode grayscale pixels with the simplified JPEG 2000-style wavelet codec."""

    return Jpeg2000Encoder.encode(width, height, pixels, levels, quantization_step)


def decode(encoded: bytes) -> list[int]:
    """Decode a simplified JPEG 2000-style wavelet stream to grayscale pixels."""

    return Jpeg2000Encoder.decode(encoded)


__all__ = ["Jpeg2000Encoder", "MAGIC", "decode", "encode"]
