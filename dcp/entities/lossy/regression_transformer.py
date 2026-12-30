"""Linear regression fit and serialization for ``y = intercept + slope * x``."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_double,
    read_int,
    write_double,
    write_int,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class RegressionTransformer:
    """Fit ``y = intercept + slope * x`` over sample indices and reconstruct."""

    @staticmethod
    def fit_linear(values: Sequence[float]) -> list[float]:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        count = len(values)
        mean_x = (count - 1) / 2.0
        mean_y = 0.0
        for value in values:
            mean_y += value
        mean_y = 0.0 if count == 0 else mean_y / count
        covariance = 0.0
        variance_x = 0.0
        for index, value in enumerate(values):
            dx = index - mean_x
            covariance += dx * (value - mean_y)
            variance_x += dx * dx
        slope = 0.0 if variance_x == 0.0 else covariance / variance_x
        intercept = mean_y - slope * mean_x
        return [intercept, slope]

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float]) -> None:
        coefficients = RegressionTransformer.fit_linear(values)
        write_int(output, len(values))
        write_double(output, coefficients[0])
        write_double(output, coefficients[1])

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        intercept = read_double(input_stream)
        slope = read_double(input_stream)
        if count < 0:
            raise InvalidArgumentError("Invalid regression count.")
        return [intercept + slope * index for index in range(count)]
