"""Error-bounded orthogonal block float compression via DCT and scalar quantization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from dcp.entities.lossy._numeric import to_f32
from dcp.entities.lossy.scalar_quantizer import ScalarQuantizer
from dcp.entities.signal import dct_forward, dct_inverse
from dcp.errors import InvalidArgumentError


class OrthogonalBlockFloatCodec:
    """Compress float blocks with an orthonormal DCT and scalar quantization."""

    @dataclass(frozen=True)
    class Hint:
        """Immutable block configuration."""

        block_size: int
        max_absolute_error: float

        def __post_init__(self) -> None:
            if self.block_size <= 0:
                raise InvalidArgumentError(f"Block size must be positive: {self.block_size}")
            if not (self.max_absolute_error > 0.0) or math.isinf(self.max_absolute_error):
                raise InvalidArgumentError("Max absolute error must be positive and finite.")

        @property
        def step_size(self) -> float:
            return 2.0 * self.max_absolute_error / math.sqrt(self.block_size)

    @dataclass(frozen=True)
    class Result:
        """Immutable quantized DCT coefficient result."""

        value_count: int
        block_size: int
        max_absolute_error: float
        step_size: float
        coefficients: tuple[int, ...]

        @property
        def block_count(self) -> int:
            return len(self.coefficients) // self.block_size

    @staticmethod
    def compress(values: Sequence[float], hint: OrthogonalBlockFloatCodec.Hint) -> OrthogonalBlockFloatCodec.Result:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if hint is None:
            raise InvalidArgumentError("Hint must not be null.")
        float_values = [to_f32(float(value)) for value in values]
        block_size = hint.block_size
        block_count = 0 if len(float_values) == 0 else (len(float_values) + block_size - 1) // block_size
        coefficients = [0] * (block_count * block_size)
        step = hint.step_size
        for block in range(block_count):
            input_block = [0.0] * block_size
            for index in range(block_size):
                source = block * block_size + index
                input_block[index] = float_values[source] if source < len(float_values) else 0.0
            transformed = dct_forward(input_block)
            for index in range(block_size):
                coefficients[block * block_size + index] = ScalarQuantizer.quantize(transformed[index], step)
        return OrthogonalBlockFloatCodec.Result(
            value_count=len(float_values),
            block_size=block_size,
            max_absolute_error=hint.max_absolute_error,
            step_size=step,
            coefficients=tuple(coefficients),
        )

    @staticmethod
    def decompress(result: OrthogonalBlockFloatCodec.Result) -> list[float]:
        if result is None:
            raise InvalidArgumentError("Result must not be null.")
        restored = [0.0] * result.value_count
        block_size = result.block_size
        block_count = result.block_count
        for block in range(block_count):
            coefficients = [
                ScalarQuantizer.dequantize(result.coefficients[block * block_size + index], result.step_size)
                for index in range(block_size)
            ]
            spatial = dct_inverse(coefficients)
            for index in range(block_size):
                destination = block * block_size + index
                if destination < len(restored):
                    restored[destination] = to_f32(spatial[index])
        return restored
