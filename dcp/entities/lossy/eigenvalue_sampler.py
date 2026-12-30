"""Eigenvalue (PCA-style) sampler via power iteration and deflation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_doubles,
    read_int,
    write_doubles,
    write_int,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_POWER_ITERATIONS = 64


@dataclass(frozen=True)
class _Projection:
    rows: int
    dimension: int
    components: int
    mean: list[float]
    basis: list[list[float]]
    projections: list[list[float]]


class EigenvalueSampler:
    """Project and reconstruct data with leading covariance eigenvectors."""

    @staticmethod
    def sample(data: Sequence[Sequence[float]], components: int) -> list[list[float]]:
        projection = EigenvalueSampler._compute_projection(data, components)
        return EigenvalueSampler._reconstruct(
            projection.rows,
            projection.dimension,
            projection.components,
            projection.mean,
            projection.basis,
            projection.projections,
        )

    @staticmethod
    def write_to(output: BitOutputStream, data: Sequence[Sequence[float]], components: int) -> None:
        projection = EigenvalueSampler._compute_projection(data, components)
        write_int(output, projection.rows)
        write_int(output, projection.dimension)
        write_int(output, projection.components)
        if projection.rows == 0 and projection.dimension == 0:
            return
        write_doubles(output, projection.mean)
        for vector in projection.basis:
            write_doubles(output, vector)
        for values in projection.projections:
            write_doubles(output, values)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[list[float]]:
        rows = read_int(input_stream)
        dimension = read_int(input_stream)
        components = read_int(input_stream)
        if rows == 0 and dimension == 0:
            return []
        if rows < 0 or dimension < 1 or components < 0 or components > dimension:
            raise InvalidArgumentError("Invalid eigenvalue sampler header.")
        mean = read_doubles(input_stream)
        if len(mean) != dimension:
            raise InvalidArgumentError("Invalid mean dimension.")
        basis: list[list[float]] = []
        for _ in range(components):
            vector = read_doubles(input_stream)
            if len(vector) != dimension:
                raise InvalidArgumentError("Invalid basis vector dimension.")
            basis.append(vector)
        projections: list[list[float]] = []
        for _ in range(rows):
            values = read_doubles(input_stream)
            if len(values) != components:
                raise InvalidArgumentError("Invalid projection dimension.")
            projections.append(values)
        return EigenvalueSampler._reconstruct(rows, dimension, components, mean, basis, projections)

    @staticmethod
    def _reconstruct(
        rows: int,
        dimension: int,
        components: int,
        mean: Sequence[float],
        basis: Sequence[Sequence[float]],
        projections: Sequence[Sequence[float]],
    ) -> list[list[float]]:
        result: list[list[float]] = []
        for row in range(rows):
            restored = list(mean[:dimension])
            for component in range(components):
                for dim in range(dimension):
                    restored[dim] += projections[row][component] * basis[component][dim]
            result.append(restored)
        return result

    @staticmethod
    def _compute_projection(data: Sequence[Sequence[float]], components: int) -> _Projection:
        if data is None:
            raise InvalidArgumentError("Data must not be null.")
        if len(data) == 0:
            return _Projection(0, 0, 0, [], [], [])
        dimension = len(data[0])
        if dimension == 0:
            raise InvalidArgumentError("Dimension must be positive.")
        if components < 0 or components > dimension:
            raise InvalidArgumentError(f"Components must be in range 0-{dimension}: {components}")
        rows = len(data)
        for row in data:
            if len(row) != dimension:
                raise InvalidArgumentError("Invalid data dimension.")
        mean = [0.0] * dimension
        for row in data:
            for dim in range(dimension):
                mean[dim] += row[dim]
        for dim in range(dimension):
            mean[dim] /= rows
        covariance = [[0.0] * dimension for _ in range(dimension)]
        for row in data:
            for first in range(dimension):
                centered_first = row[first] - mean[first]
                for second in range(first, dimension):
                    covariance[first][second] += centered_first * (row[second] - mean[second])
        for first in range(dimension):
            for second in range(first, dimension):
                covariance[first][second] /= rows
                covariance[second][first] = covariance[first][second]
        basis: list[list[float]] = []
        for component in range(components):
            vector = [0.0] * dimension
            vector[component % dimension] = 1.0
            for _ in range(_POWER_ITERATIONS):
                next_vector = EigenvalueSampler._multiply(covariance, vector)
                norm = EigenvalueSampler._norm(next_vector)
                if norm < 1e-12:
                    vector = [0.0] * dimension
                    break
                vector = [next_vector[dim] / norm for dim in range(dimension)]
            eigenvalue = EigenvalueSampler._dot(vector, EigenvalueSampler._multiply(covariance, vector))
            basis.append(list(vector))
            for first in range(dimension):
                for second in range(dimension):
                    covariance[first][second] -= eigenvalue * vector[first] * vector[second]
        projections: list[list[float]] = []
        for row_index in range(rows):
            row_projections: list[float] = []
            for component in range(components):
                projection = 0.0
                for dim in range(dimension):
                    projection += (data[row_index][dim] - mean[dim]) * basis[component][dim]
                row_projections.append(projection)
            projections.append(row_projections)
        return _Projection(rows, dimension, components, mean, basis, projections)

    @staticmethod
    def _multiply(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
        result: list[float] = []
        for row in range(len(vector)):
            total = 0.0
            for column in range(len(vector)):
                total += matrix[row][column] * vector[column]
            result.append(total)
        return result

    @staticmethod
    def _dot(first: Sequence[float], second: Sequence[float]) -> float:
        total = 0.0
        for index in range(len(first)):
            total += first[index] * second[index]
        return total

    @staticmethod
    def _norm(values: Sequence[float]) -> float:
        return math.sqrt(EigenvalueSampler._dot(values, values))
