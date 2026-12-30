"""Self-similar decimation storing a coarse sample and interpolating it."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_doubles,
    read_int,
    write_doubles,
    write_int,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class FractalTransformer:
    """Store every ``stride``-th sample and linearly interpolate the rest."""

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], stride: int) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if stride < 1:
            raise InvalidArgumentError(f"Stride must be >= 1: {stride}")
        coarse_length = 0 if len(values) == 0 else ((len(values) - 1) // stride) + 1
        coarse = [values[index * stride] for index in range(coarse_length)]
        write_int(output, len(values))
        write_int(output, stride)
        write_doubles(output, coarse)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        length = read_int(input_stream)
        stride = read_int(input_stream)
        coarse = read_doubles(input_stream)
        if length < 0 or stride < 1:
            raise InvalidArgumentError("Invalid fractal transform header.")
        if length > 0 and ((length - 1) // stride) >= len(coarse):
            raise InvalidArgumentError("Invalid fractal transform header.")
        result: list[float] = []
        for index in range(length):
            coarse_index = index // stride
            if coarse_index + 1 >= len(coarse):
                result.append(coarse[coarse_index])
            else:
                fraction = (index % stride) / stride
                result.append(coarse[coarse_index] + fraction * (coarse[coarse_index + 1] - coarse[coarse_index]))
        return result
