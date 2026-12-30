"""Uniform scalar quantizer with a fixed step size."""

from __future__ import annotations

import math
from typing import Sequence, Union, overload

from dcp.entities.lossy._codec_support import (
    read_double,
    read_int,
    write_double,
    write_int,
)
from dcp.entities.lossy._numeric import java_round_double
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_BYTE_SEQUENCE = Union[bytes, bytearray, memoryview]


def _validate_step(step_size: float) -> None:
    if not (step_size > 0.0) or math.isinf(step_size):
        raise InvalidArgumentError("Step size must be positive and finite.")


class ScalarQuantizer:
    """Quantize values to signed integers with a fixed step size."""

    @staticmethod
    @overload
    def quantize(value: float, step_size: float) -> int: ...

    @staticmethod
    @overload
    def quantize(value: Sequence[float], step_size: float) -> list[int]: ...

    @staticmethod
    def quantize(value: Union[float, Sequence[float]], step_size: float) -> Union[int, list[int]]:
        if isinstance(value, (int, float)):
            return ScalarQuantizer._quantize_one(float(value), step_size)
        if value is None:
            raise InvalidArgumentError("Values must not be null.")
        _validate_step(step_size)
        return [ScalarQuantizer._quantize_one(float(item), step_size) for item in value]

    @staticmethod
    def _quantize_one(value: float, step_size: float) -> int:
        _validate_step(step_size)
        if not math.isfinite(value):
            raise InvalidArgumentError(f"Value must be finite: {value}")
        quantized = java_round_double(value / step_size)
        if quantized < -(1 << 31) or quantized > (1 << 31) - 1:
            raise InvalidArgumentError(f"Quantized value out of range: {quantized}")
        return quantized

    @staticmethod
    @overload
    def dequantize(quantized: int, step_size: float) -> float: ...

    @staticmethod
    @overload
    def dequantize(quantized: _BYTE_SEQUENCE, step_size: float) -> list[float]: ...

    @staticmethod
    @overload
    def dequantize(quantized: Sequence[int], step_size: float) -> list[float]: ...

    @staticmethod
    def dequantize(quantized: Union[int, _BYTE_SEQUENCE, Sequence[int]], step_size: float) -> Union[float, list[float]]:
        if isinstance(quantized, int):
            _validate_step(step_size)
            return quantized * step_size
        if quantized is None:
            raise InvalidArgumentError("Quantized values must not be null.")
        _validate_step(step_size)
        if isinstance(quantized, (bytes, bytearray, memoryview)):
            return [(byte - 256 if byte >= 128 else byte) * step_size for byte in bytes(quantized)]
        return [value * step_size for value in quantized]

    @staticmethod
    def quantize_values(values: Sequence[float], step_size: float) -> list[int]:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        _validate_step(step_size)
        return [ScalarQuantizer._quantize_one(float(value), step_size) for value in values]

    @staticmethod
    def dequantize_values(quantized: Sequence[int], step_size: float) -> list[float]:
        if quantized is None:
            raise InvalidArgumentError("Quantized values must not be null.")
        _validate_step(step_size)
        return [value * step_size for value in quantized]

    @staticmethod
    def dequantize_bytes(quantized: _BYTE_SEQUENCE, step_size: float) -> list[float]:
        if quantized is None:
            raise InvalidArgumentError("Quantized values must not be null.")
        _validate_step(step_size)
        return [(byte - 256 if byte >= 128 else byte) * step_size for byte in bytes(quantized)]

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], step_size: float) -> None:
        quantized = ScalarQuantizer.quantize_values(values, step_size)
        write_int(output, len(quantized))
        write_double(output, step_size)
        for value in quantized:
            write_int(output, value)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        step_size = read_double(input_stream)
        if count < 0 or not (step_size > 0.0):
            raise InvalidArgumentError("Invalid scalar quantizer header.")
        return [read_int(input_stream) * step_size for _ in range(count)]
