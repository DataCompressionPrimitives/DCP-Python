"""Projection of points onto selected dimensions with matrix serialization."""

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


class DimensionalSampler:
    """Sample selected dimensions from points and serialize the sampled matrix."""

    @staticmethod
    def sample(points: Sequence[Sequence[float]], dimensions: Sequence[int]) -> list[list[float]]:
        if points is None or dimensions is None:
            raise InvalidArgumentError("Points and dimensions must not be null.")
        result: list[list[float]] = []
        for row_index, point in enumerate(points):
            if point is None:
                raise InvalidArgumentError("Point row is null.")
            sampled_row: list[float] = []
            for dimension in dimensions:
                if dimension < 0 or dimension >= len(point):
                    raise InvalidArgumentError(f"Dimension out of range: {dimension}")
                sampled_row.append(point[dimension])
            result.append(sampled_row)
        return result

    @staticmethod
    def write_to(output: BitOutputStream, points: Sequence[Sequence[float]], dimensions: Sequence[int]) -> None:
        sampled = DimensionalSampler.sample(points, dimensions)
        write_int(output, len(sampled))
        write_int(output, len(dimensions))
        for dimension in dimensions:
            write_int(output, dimension)
        for row in sampled:
            for value in row:
                write_double(output, value)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[list[float]]:
        rows = read_int(input_stream)
        columns = read_int(input_stream)
        if rows < 0 or columns < 0:
            raise InvalidArgumentError("Invalid sampled matrix dimensions.")
        for _ in range(columns):
            read_int(input_stream)
        result: list[list[float]] = []
        for _ in range(rows):
            result.append([read_double(input_stream) for _ in range(columns)])
        return result

    @staticmethod
    def read_dimensions(input_stream: BitInputStream) -> list[int]:
        read_int(input_stream)
        columns = read_int(input_stream)
        if columns < 0:
            raise InvalidArgumentError("Invalid sampled matrix dimensions.")
        return [read_int(input_stream) for _ in range(columns)]

    @staticmethod
    def flatten(values: Sequence[Sequence[float]]) -> list[float]:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        rows = len(values)
        columns = 0 if rows == 0 else len(values[0])
        result: list[float] = []
        for row in values:
            if len(row) < columns:
                raise InvalidArgumentError("Invalid matrix row length.")
            result.extend(row[:columns])
        return result
