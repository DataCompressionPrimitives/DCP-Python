"""Fixed-width band quantization with midpoint reconstruction."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_double,
    read_int,
    write_double,
    write_int,
)
from dcp.entities.lossy._numeric import java_min_f64, java_round_double, to_int32
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class BandingTransformer:
    """Quantize values into fixed-width bands and reconstruct band midpoints."""

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], band_width: float) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if not (band_width > 0.0) or band_width == float("inf"):
            raise InvalidArgumentError("Band width must be positive and finite.")
        origin = 0.0
        if len(values) > 0:
            origin = values[0]
            for value in values:
                origin = java_min_f64(origin, value)
        write_int(output, len(values))
        write_double(output, origin)
        write_double(output, band_width)
        for value in values:
            band = java_round_double((value - origin) / band_width)
            write_int(output, to_int32(band))

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        origin = read_double(input_stream)
        band_width = read_double(input_stream)
        if count < 0 or not (band_width > 0.0):
            raise InvalidArgumentError("Invalid banding header.")
        result: list[float] = []
        for _ in range(count):
            band = read_int(input_stream)
            result.append(origin + (band + 0.5) * band_width)
        return result
