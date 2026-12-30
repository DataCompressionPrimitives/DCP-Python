"""One-dimensional k-means clustering transformer."""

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
from dcp.entities.lossy._numeric import java_max_f64, java_min_f64
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class ClusteringTransformer:
    """Cluster 1-D values, storing centroids and per-value cluster assignments."""

    @staticmethod
    def write_to(
        output: BitOutputStream,
        values: Sequence[float],
        cluster_count: int,
        iterations: int,
    ) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if cluster_count < 1 or cluster_count > 256:
            raise InvalidArgumentError(f"Cluster count must be 1-256: {cluster_count}")
        if iterations < 0:
            raise InvalidArgumentError("Iterations cannot be negative.")
        minimum = float("inf")
        maximum = float("-inf")
        for value in values:
            minimum = java_min_f64(minimum, value)
            maximum = java_max_f64(maximum, value)
        if len(values) == 0:
            minimum = 0.0
            maximum = 0.0
        actual_clusters = max(1, min(cluster_count, len(values)))
        centroids: list[float] = []
        for index in range(actual_clusters):
            if actual_clusters == 1:
                centroids.append((minimum + maximum) / 2.0)
            else:
                centroids.append(minimum + ((maximum - minimum) * index) / (actual_clusters - 1))
        assignments = [0] * len(values)
        for _ in range(iterations):
            sums = [0.0] * actual_clusters
            counts = [0] * actual_clusters
            for index, value in enumerate(values):
                assignment = ClusteringTransformer._nearest(centroids, value)
                assignments[index] = assignment
                sums[assignment] += value
                counts[assignment] += 1
            for cluster in range(actual_clusters):
                if counts[cluster] > 0:
                    centroids[cluster] = sums[cluster] / counts[cluster]
        for index, value in enumerate(values):
            assignments[index] = ClusteringTransformer._nearest(centroids, value)
        bits_per_cluster = 1 if actual_clusters <= 1 else (actual_clusters - 1).bit_length()
        write_int(output, len(values))
        write_int(output, actual_clusters)
        write_int(output, bits_per_cluster)
        for centroid in centroids:
            write_double(output, centroid)
        for assignment in assignments:
            write_unsigned(output, assignment, bits_per_cluster)

    @staticmethod
    def _nearest(centroids: Sequence[float], value: float) -> int:
        best_index = 0
        best_distance = abs(value - centroids[0])
        for index in range(1, len(centroids)):
            distance = abs(value - centroids[index])
            if distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        cluster_count = read_int(input_stream)
        bits_per_cluster = read_int(input_stream)
        if count < 0 or cluster_count < 1 or cluster_count > 256 or bits_per_cluster < 1 or bits_per_cluster > 8:
            raise InvalidArgumentError("Invalid clustering header.")
        centroids = [read_double(input_stream) for _ in range(cluster_count)]
        result: list[float] = []
        for _ in range(count):
            cluster = read_unsigned(input_stream, bits_per_cluster)
            if cluster < 0 or cluster >= cluster_count:
                raise InvalidArgumentError(f"Cluster index out of range: {cluster}")
            result.append(centroids[cluster])
        return result
