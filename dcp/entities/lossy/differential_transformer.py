"""Differential transform storing successive differences.

The decoded values integrate the stored deltas.
"""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import read_doubles, write_doubles
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class DifferentialTransformer:
    """Store successive differences and reconstruct by integration."""

    @staticmethod
    def transform(values: Sequence[float]) -> list[float]:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        deltas: list[float] = []
        previous = 0.0
        for value in values:
            deltas.append(value - previous)
            previous = value
        return deltas

    @staticmethod
    def inverse(deltas: Sequence[float]) -> list[float]:
        if deltas is None:
            raise InvalidArgumentError("Deltas must not be null.")
        values: list[float] = []
        running = 0.0
        for delta in deltas:
            running += delta
            values.append(running)
        return values

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float]) -> None:
        write_doubles(output, DifferentialTransformer.transform(values))

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        return DifferentialTransformer.inverse(read_doubles(input_stream))
