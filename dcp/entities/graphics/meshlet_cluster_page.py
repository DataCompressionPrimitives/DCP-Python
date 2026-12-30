"""Fixed-capacity meshlet cluster page with localized vertex indices."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError

_POSITION_COMPONENTS = 3
_MINIMUM_PREDICTOR_VERTICES = 3


class MeshletClusterPage:
    """Immutable meshlet page using high-water-mark local vertex indices."""

    def __init__(
        self,
        page_id: int,
        max_vertices: int,
        local_indices: Sequence[int],
        positions: Sequence[float],
        predictors: Sequence[int],
    ) -> None:
        self._page_id = page_id
        self._max_vertices = max_vertices
        self._local_indices = tuple(local_indices)
        self._positions = tuple(positions)
        self._predictors = tuple(predictors)

    @classmethod
    def build(
        cls,
        page_id: int,
        max_vertices: int,
        global_indices: Sequence[int],
        global_positions: Sequence[float],
    ) -> "MeshletClusterPage":
        """Build a page by localizing global vertex references in first-seen order."""

        if page_id < 0:
            raise InvalidArgumentError("Page id must be non-negative.")
        if max_vertices <= 0:
            raise InvalidArgumentError("Max vertices must be positive.")
        if global_indices is None or global_positions is None:
            raise InvalidArgumentError("Indices and positions must not be null.")
        if len(global_positions) % _POSITION_COMPONENTS != 0:
            raise InvalidArgumentError("Global positions must contain xyz triples.")
        global_vertex_count = len(global_positions) // _POSITION_COMPONENTS
        local_by_global: dict[int, int] = {}
        local_indices = [0] * len(global_indices)
        local_positions = [0.0] * (max_vertices * _POSITION_COMPONENTS)
        predictors = [0] * len(global_indices)
        local_count = 0
        for index, global_index in enumerate(global_indices):
            if global_index < 0 or global_index >= global_vertex_count:
                raise InvalidArgumentError("Meshlet global vertex index out of range.")
            if global_index not in local_by_global:
                if local_count >= max_vertices:
                    raise InvalidArgumentError("Meshlet page capacity exceeded.")
                local = local_count
                local_count += 1
                local_by_global[global_index] = local
                for axis in range(_POSITION_COMPONENTS):
                    predicted = 0.0
                    predictor_index = -1
                    if local_count >= _MINIMUM_PREDICTOR_VERTICES:
                        predictor_index = local - 1
                        first = max(0, local - 2) * _POSITION_COMPONENTS
                        second = max(0, local - 1) * _POSITION_COMPONENTS
                        if global_vertex_count > 0:
                            predicted = (
                                global_positions[first + axis]
                                + global_positions[second + axis]
                                - global_positions[
                                    max(0, local - _MINIMUM_PREDICTOR_VERTICES) * _POSITION_COMPONENTS + axis
                                ]
                            )
                    local_positions[local * _POSITION_COMPONENTS + axis] = predicted + (
                        global_positions[global_index * _POSITION_COMPONENTS + axis] - predicted
                    )
                    predictors[index] = predictor_index
            else:
                local = local_by_global[global_index]
            local_indices[index] = local
            predictors[index] = local
        return cls(
            page_id,
            max_vertices,
            local_indices,
            local_positions[: local_count * _POSITION_COMPONENTS],
            predictors,
        )

    @property
    def page_id(self) -> int:
        return self._page_id

    @property
    def vertex_count(self) -> int:
        return len(self._positions) // _POSITION_COMPONENTS

    @property
    def local_indices(self) -> tuple[int, ...]:
        return self._local_indices

    @property
    def local_positions(self) -> tuple[float, ...]:
        return self._positions

    @property
    def predictors(self) -> tuple[int, ...]:
        return self._predictors

    def position(self, local_index: int) -> tuple[float, float, float]:
        if local_index < 0 or local_index >= self.vertex_count:
            raise IndexOutOfBoundsError(f"Local vertex index out of range: {local_index}")
        base = local_index * _POSITION_COMPONENTS
        return (
            self._positions[base],
            self._positions[base + 1],
            self._positions[base + 2],
        )
