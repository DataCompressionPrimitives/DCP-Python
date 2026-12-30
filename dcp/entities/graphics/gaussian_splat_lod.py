"""3D Gaussian splat cluster-LOD orderings, proxy splats and residuals."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.entities.graphics.morton3d import Morton3D
from dcp.errors import InvalidArgumentError

_SPATIAL_COMPONENTS = 3


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


class Splat:
    """Immutable Gaussian splat subset used for LOD clustering."""

    def __init__(
        self,
        position: Sequence[float],
        scale: Sequence[float],
        packed_rotation: int,
        opacity: float,
        spherical_harmonics: Sequence[float],
    ) -> None:
        if position is None or len(position) != _SPATIAL_COMPONENTS:
            raise InvalidArgumentError(f"Position must contain {_SPATIAL_COMPONENTS} components.")
        if scale is None or len(scale) != _SPATIAL_COMPONENTS:
            raise InvalidArgumentError(f"Scale must contain {_SPATIAL_COMPONENTS} components.")
        if spherical_harmonics is None:
            raise InvalidArgumentError("Spherical harmonics must not be null.")
        self._position = (float(position[0]), float(position[1]), float(position[2]))
        self._scale = (float(scale[0]), float(scale[1]), float(scale[2]))
        self._packed_rotation = packed_rotation
        self._opacity = opacity
        self._spherical_harmonics = tuple(float(value) for value in spherical_harmonics)

    @property
    def position(self) -> tuple[float, float, float]:
        return self._position

    @property
    def scale(self) -> tuple[float, float, float]:
        return self._scale

    @property
    def packed_rotation(self) -> int:
        return self._packed_rotation

    @property
    def opacity(self) -> float:
        return self._opacity

    @property
    def spherical_harmonics(self) -> tuple[float, ...]:
        return self._spherical_harmonics

    def __repr__(self) -> str:
        return (
            f"Splat(position={self._position!r}, scale={self._scale!r}, "
            f"packed_rotation={self._packed_rotation!r}, opacity={self._opacity!r}, "
            f"spherical_harmonics={self._spherical_harmonics!r})"
        )


class Cluster:
    """Immutable cluster with a parent proxy splat and exact child position residuals."""

    def __init__(
        self,
        parent: Splat,
        children: Sequence[Splat],
        position_residuals: Sequence[Sequence[float]],
    ) -> None:
        self._parent = parent
        self._children = tuple(children)
        self._position_residuals = tuple(
            (float(residual[0]), float(residual[1]), float(residual[2])) for residual in position_residuals
        )

    @property
    def parent(self) -> Splat:
        return self._parent

    @property
    def child_count(self) -> int:
        return len(self._children)

    @property
    def children(self) -> tuple[Splat, ...]:
        return self._children

    @property
    def position_residuals(self) -> tuple[tuple[float, float, float], ...]:
        return self._position_residuals

    def reconstruct_child_positions(self) -> tuple[tuple[float, float, float], ...]:
        """Reconstruct exact child positions as parent position plus residual."""

        parent_position = self._parent.position
        return tuple(
            (
                parent_position[0] + residual[0],
                parent_position[1] + residual[1],
                parent_position[2] + residual[2],
            )
            for residual in self._position_residuals
        )


class GaussianSplatLod:
    """Morton ordering and parent proxy construction for Gaussian splat clusters."""

    @staticmethod
    def _quantize(value: float, minimum: float, maximum: float, maximum_coordinate: int) -> int:
        span = maximum - minimum
        if span == 0.0:
            return 0
        normalized = (value - minimum) / span
        return max(0, min(maximum_coordinate, _java_round(normalized * maximum_coordinate)))

    @staticmethod
    def sort_by_morton(splats: Sequence[Splat]) -> list[Splat]:
        """Return splats ordered by the Morton code of their positions."""

        if splats is None:
            raise InvalidArgumentError("Splats must not be null.")
        if len(splats) == 0:
            return []
        for splat in splats:
            if splat is None:
                raise InvalidArgumentError("Splat must not be null.")
        minimum = [math.inf, math.inf, math.inf]
        maximum = [-math.inf, -math.inf, -math.inf]
        for splat in splats:
            position = splat.position
            for axis in range(_SPATIAL_COMPONENTS):
                minimum[axis] = min(minimum[axis], position[axis])
                maximum[axis] = max(maximum[axis], position[axis])
        maximum_coordinate = (1 << Morton3D.BITS_PER_COORDINATE) - 1
        x: list[int] = []
        y: list[int] = []
        z: list[int] = []
        for splat in splats:
            position = splat.position
            x.append(GaussianSplatLod._quantize(position[0], minimum[0], maximum[0], maximum_coordinate))
            y.append(GaussianSplatLod._quantize(position[1], minimum[1], maximum[1], maximum_coordinate))
            z.append(GaussianSplatLod._quantize(position[2], minimum[2], maximum[2], maximum_coordinate))
        order = Morton3D.sort_order(x, y, z)
        return [splats[index] for index in order]

    @staticmethod
    def build_clusters(splats: Sequence[Splat], cluster_size: int) -> list[Cluster]:
        """Group Morton-sorted splats into clusters with mean proxy parents."""

        if splats is None:
            raise InvalidArgumentError("Splats must not be null.")
        if cluster_size <= 0:
            raise InvalidArgumentError(f"Cluster size must be positive: {cluster_size}")
        if len(splats) == 0:
            return []
        sorted_splats = GaussianSplatLod.sort_by_morton(splats)
        clusters: list[Cluster] = []
        for start in range(0, len(sorted_splats), cluster_size):
            end = min(len(sorted_splats), start + cluster_size)
            clusters.append(GaussianSplatLod._build_cluster(sorted_splats, start, end))
        return clusters

    @staticmethod
    def _build_cluster(sorted_splats: Sequence[Splat], start: int, end: int) -> Cluster:
        count = end - start
        position = [0.0, 0.0, 0.0]
        scale = [0.0, 0.0, 0.0]
        opacity = 0.0
        harmonic_count = len(sorted_splats[start].spherical_harmonics)
        harmonics = [0.0] * harmonic_count
        for index in range(start, end):
            splat = sorted_splats[index]
            if len(splat.spherical_harmonics) != harmonic_count:
                raise InvalidArgumentError("Splat spherical-harmonic lengths must match.")
            for axis in range(_SPATIAL_COMPONENTS):
                position[axis] += splat.position[axis]
                scale[axis] += splat.scale[axis]
            opacity += splat.opacity
            for harmonic in range(harmonic_count):
                harmonics[harmonic] += splat.spherical_harmonics[harmonic]
        parent_position = tuple(value / count for value in position)
        parent_scale = tuple(value / count for value in scale)
        parent_harmonics = tuple(value / count for value in harmonics)
        parent = Splat(
            parent_position,
            parent_scale,
            sorted_splats[start].packed_rotation,
            opacity / count,
            parent_harmonics,
        )
        children = tuple(sorted_splats[start:end])
        residuals = tuple(
            (
                child.position[0] - parent_position[0],
                child.position[1] - parent_position[1],
                child.position[2] - parent_position[2],
            )
            for child in children
        )
        return Cluster(parent, children, residuals)


GaussianSplatLod.Splat = Splat  # type: ignore[attr-defined]
GaussianSplatLod.Cluster = Cluster  # type: ignore[attr-defined]
