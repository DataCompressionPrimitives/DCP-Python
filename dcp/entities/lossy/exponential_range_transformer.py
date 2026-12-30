"""Logarithmic-range quantization for positive values spanning many decades."""

from __future__ import annotations

import math
from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_double,
    read_int,
    read_unsigned,
    write_double,
    write_int,
    write_unsigned,
)
from dcp.entities.lossy._numeric import java_exp, java_round_double
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class ExponentialRangeTransformer:
    """Quantize positive values uniformly in log space."""

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], bits: int) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if bits < 1 or bits > 32:
            raise InvalidArgumentError(f"Bits must be 1-32: {bits}")
        minimum_log = float("inf")
        maximum_log = float("-inf")
        for value in values:
            if not (value > 0.0) or value == float("inf"):
                raise InvalidArgumentError(f"Exponential range values must be positive finite: {value}")
            logarithm = math.log(value)
            if logarithm < minimum_log:
                minimum_log = logarithm
            if logarithm > maximum_log:
                maximum_log = logarithm
        if len(values) == 0:
            minimum_log = 0.0
            maximum_log = 0.0
        levels = (1 << bits) - 1
        log_range = maximum_log - minimum_log
        write_int(output, len(values))
        write_int(output, bits)
        write_double(output, minimum_log)
        write_double(output, maximum_log)
        for value in values:
            quantized = (
                0 if log_range == 0.0 else java_round_double(((math.log(value) - minimum_log) / log_range) * levels)
            )
            write_unsigned(output, quantized, bits)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        bits = read_int(input_stream)
        if count < 0 or bits < 1 or bits > 32:
            raise InvalidArgumentError("Invalid exponential range header.")
        minimum_log = read_double(input_stream)
        maximum_log = read_double(input_stream)
        levels = float((1 << bits) - 1)
        result: list[float] = []
        for _ in range(count):
            quantized = read_unsigned(input_stream, bits)
            if levels == 0.0:
                logarithm = minimum_log
            else:
                logarithm = minimum_log + (quantized / levels) * (maximum_log - minimum_log)
            result.append(java_exp(logarithm))
        return result
