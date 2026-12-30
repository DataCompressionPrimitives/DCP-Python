"""Dynamic-range mapping to fixed-width unsigned levels."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_double,
    read_int,
    read_unsigned,
    write_double,
    write_int,
    write_unsigned,
)
from dcp.entities.lossy._numeric import java_max_f64, java_min_f64, java_round_double
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class DynamicRangeTransformer:
    """Map values from their observed range to fixed-width unsigned integers."""

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], bits: int) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if bits < 1 or bits > 32:
            raise InvalidArgumentError(f"Bits must be 1-32: {bits}")
        minimum = float("inf")
        maximum = float("-inf")
        for value in values:
            if value != value or value == float("inf") or value == float("-inf"):
                raise InvalidArgumentError("Values must be finite.")
            minimum = java_min_f64(minimum, value)
            maximum = java_max_f64(maximum, value)
        if len(values) == 0:
            minimum = 0.0
            maximum = 0.0
        levels = (1 << bits) - 1
        value_range = maximum - minimum
        write_int(output, len(values))
        write_int(output, bits)
        write_double(output, minimum)
        write_double(output, maximum)
        for value in values:
            quantized = 0 if value_range == 0.0 else java_round_double(((value - minimum) / value_range) * levels)
            write_unsigned(output, quantized, bits)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        bits = read_int(input_stream)
        if count < 0 or bits < 1 or bits > 32:
            raise InvalidArgumentError("Invalid dynamic range header.")
        minimum = read_double(input_stream)
        maximum = read_double(input_stream)
        levels = float((1 << bits) - 1)
        result: list[float] = []
        for _ in range(count):
            quantized = read_unsigned(input_stream, bits)
            if levels == 0.0:
                result.append(minimum)
            else:
                result.append(minimum + (quantized / levels) * (maximum - minimum))
        return result
