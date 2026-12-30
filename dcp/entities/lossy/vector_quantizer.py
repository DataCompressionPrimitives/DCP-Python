"""Vector quantizer with k-means codebook training and index assignment."""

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
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class VectorQuantizer:
    """Train a k-means codebook and encode vectors as codebook indices."""

    @staticmethod
    def write_to(
        output: BitOutputStream,
        vectors: Sequence[Sequence[float]],
        codebook_size: int,
        iterations: int,
    ) -> None:
        if vectors is None:
            raise InvalidArgumentError("Vectors must not be null.")
        if len(vectors) == 0:
            write_int(output, 0)
            write_int(output, 0)
            write_int(output, 1)
            return
        dimension = len(vectors[0])
        if dimension == 0:
            raise InvalidArgumentError("Vector dimension must be positive.")
        if codebook_size < 1 or codebook_size > 256:
            raise InvalidArgumentError(f"Codebook size must be 1-256: {codebook_size}")
        if iterations < 0:
            raise InvalidArgumentError("Iterations cannot be negative.")
        for vector in vectors:
            if len(vector) != dimension:
                raise InvalidArgumentError("Invalid vector dimension.")
        actual_size = min(codebook_size, len(vectors))
        centroids = [[float(value) for value in vectors[cluster]] for cluster in range(actual_size)]
        assignments = [0] * len(vectors)
        for _ in range(iterations):
            sums = [[0.0] * dimension for _ in range(actual_size)]
            counts = [0] * actual_size
            for index, vector in enumerate(vectors):
                nearest = VectorQuantizer._nearest(centroids, vector)
                assignments[index] = nearest
                counts[nearest] += 1
                for dim in range(dimension):
                    sums[nearest][dim] += vector[dim]
            for cluster in range(actual_size):
                if counts[cluster] > 0:
                    centroids[cluster] = [sums[cluster][dim] / counts[cluster] for dim in range(dimension)]
        for index, vector in enumerate(vectors):
            assignments[index] = VectorQuantizer._nearest(centroids, vector)
        bits_per_index = 1 if actual_size <= 1 else (actual_size - 1).bit_length()
        write_int(output, len(vectors))
        write_int(output, dimension)
        write_int(output, actual_size)
        write_int(output, bits_per_index)
        for centroid in centroids:
            for value in centroid:
                write_double(output, value)
        for assignment in assignments:
            write_unsigned(output, assignment, bits_per_index)

    @staticmethod
    def _nearest(centroids: Sequence[Sequence[float]], vector: Sequence[float]) -> int:
        best_index = 0
        best_distance = VectorQuantizer._distance(centroids[0], vector)
        for index in range(1, len(centroids)):
            distance = VectorQuantizer._distance(centroids[index], vector)
            if distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    @staticmethod
    def _distance(first: Sequence[float], second: Sequence[float]) -> float:
        total = 0.0
        for dim in range(len(first)):
            difference = first[dim] - second[dim]
            total += difference * difference
        return total

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[list[float]]:
        vector_count = read_int(input_stream)
        dimension = read_int(input_stream)
        codebook_size = read_int(input_stream)
        if vector_count == 0 and dimension == 0:
            return []
        if vector_count < 0 or dimension < 1 or codebook_size < 1 or codebook_size > 256:
            raise InvalidArgumentError("Invalid vector quantizer header.")
        bits_per_index = read_int(input_stream)
        if bits_per_index < 1 or bits_per_index > 8:
            raise InvalidArgumentError("Invalid vector index width.")
        centroids = [[read_double(input_stream) for _ in range(dimension)] for _ in range(codebook_size)]
        result: list[list[float]] = []
        for _ in range(vector_count):
            cluster = read_unsigned(input_stream, bits_per_index)
            if cluster < 0 or cluster >= codebook_size:
                raise InvalidArgumentError(f"Vector index out of range: {cluster}")
            result.append(list(centroids[cluster]))
        return result
