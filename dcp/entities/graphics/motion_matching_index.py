"""Immutable feature index for nearest-neighbour motion-matching queries."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.errors import InvalidArgumentError


@dataclass(frozen=True)
class Match:
    """Nearest-neighbour match result."""

    index: int
    distance: float


class MotionMatchingIndex:
    """Immutable feature index returning nearest feature vectors."""

    def __init__(self, features: Sequence[Sequence[float]]) -> None:
        if features is None or len(features) == 0:
            raise InvalidArgumentError("Features must not be null or empty.")
        if features[0] is None:
            raise InvalidArgumentError("Feature rows must have equal dimensions.")
        dimensions = len(features[0])
        if dimensions <= 0:
            raise InvalidArgumentError("Feature dimension must be positive.")
        copied: list[tuple[float, ...]] = []
        for row in features:
            if row is None or len(row) != dimensions:
                raise InvalidArgumentError("Feature rows must have equal dimensions.")
            values: list[float] = []
            for value in row:
                if not math.isfinite(value):
                    raise InvalidArgumentError("Feature values must be finite.")
                values.append(float(value))
            copied.append(tuple(values))
        self._features = tuple(copied)
        self._dimensions = dimensions

    @property
    def size(self) -> int:
        return len(self._features)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def find_nearest(self, query: Sequence[float]) -> Match:
        """Return the nearest stored feature row to ``query``."""

        if query is None or len(query) != self._dimensions:
            raise InvalidArgumentError("Query must match the feature dimension.")
        for value in query:
            if not math.isfinite(value):
                raise InvalidArgumentError("Query values must be finite.")
        best = 0
        best_distance = self._distance(self._features[0], query)
        for row in range(1, len(self._features)):
            candidate = self._distance(self._features[row], query)
            if candidate < best_distance:
                best_distance = candidate
                best = row
        return Match(best, best_distance)

    @staticmethod
    def _distance(a: Sequence[float], b: Sequence[float]) -> float:
        squared = 0.0
        for index in range(len(a)):
            difference = float(a[index]) - float(b[index])
            squared += difference * difference
        return math.sqrt(squared)


MotionMatchingIndex.Match = Match  # type: ignore[attr-defined]
