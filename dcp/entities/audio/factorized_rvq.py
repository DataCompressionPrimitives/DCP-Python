"""L2-normalized factorized residual vector quantization (RVQ)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.errors import InvalidArgumentError

SKIP = -1


@dataclass(frozen=True)
class Result:
    """Immutable RVQ selection result."""

    indices: tuple[int, ...]
    reconstruction: tuple[float, ...]


class FactorizedRvq:
    """Stateless factorized residual vector quantization helpers."""

    SKIP = SKIP

    @staticmethod
    def normalize(vector: Sequence[float]) -> tuple[float, ...]:
        """Return the unit-norm direction of ``vector``."""

        if vector is None:
            raise InvalidArgumentError("Vector must not be null.")
        norm = 0.0
        for value in vector:
            if not math.isfinite(value):
                raise InvalidArgumentError("Vector values must be finite.")
            norm += float(value) * float(value)
        if norm == 0.0:
            raise InvalidArgumentError("Vector must have non-zero norm.")
        length = math.sqrt(norm)
        return tuple(float(value) / length for value in vector)

    @staticmethod
    def quantize(vector: Sequence[float], codebooks: Sequence[Sequence[Sequence[float]]]) -> Result:
        """Quantize ``vector`` stage by stage, skipping stages that do not reduce error."""

        if vector is None:
            raise InvalidArgumentError("Vector must not be null.")
        if codebooks is None or len(codebooks) == 0:
            raise InvalidArgumentError("Codebooks must not be null or empty.")
        dimension = len(vector)
        if dimension == 0:
            raise InvalidArgumentError("Vector must not be empty.")
        for value in vector:
            if not math.isfinite(value):
                raise InvalidArgumentError("Vector values must be finite.")
        residual = [float(value) for value in vector]
        reconstruction = [0.0] * dimension
        indices = [0] * len(codebooks)
        for stage in range(len(codebooks)):
            codebook = codebooks[stage]
            if codebook is None or len(codebook) == 0:
                raise InvalidArgumentError("Codebook stage must not be empty.")
            residual_squared = sum(value * value for value in residual)
            best = -1
            best_distance = math.inf
            for entry in range(len(codebook)):
                candidate = codebook[entry]
                if candidate is None or len(candidate) != dimension:
                    raise InvalidArgumentError("Codebook entry dimension mismatch.")
                distance = 0.0
                for axis in range(dimension):
                    candidate_value = float(candidate[axis])
                    if not math.isfinite(candidate_value):
                        raise InvalidArgumentError("Codebook values must be finite.")
                    difference = residual[axis] - candidate_value
                    distance += difference * difference
                if distance < best_distance:
                    best_distance = distance
                    best = entry
            if best_distance >= residual_squared:
                indices[stage] = SKIP
                continue
            indices[stage] = best
            best_entry = codebook[best]
            for axis in range(dimension):
                residual[axis] -= best_entry[axis]
                reconstruction[axis] += best_entry[axis]
        return Result(tuple(indices), tuple(reconstruction))

    @staticmethod
    def reconstruct(indices: Sequence[int], codebooks: Sequence[Sequence[Sequence[float]]]) -> tuple[float, ...]:
        """Sum the selected stage vectors into a reconstruction."""

        if indices is None or codebooks is None or len(indices) != len(codebooks) or len(indices) == 0:
            raise InvalidArgumentError("Indices and codebooks must match.")
        dimension = -1
        if len(codebooks) > 0 and codebooks[0] is not None and len(codebooks[0]) > 0 and codebooks[0][0] is not None:
            dimension = len(codebooks[0][0])
        if dimension <= 0:
            raise InvalidArgumentError("Invalid codebook dimensions.")
        reconstruction = [0.0] * dimension
        for stage in range(len(codebooks)):
            codebook = codebooks[stage]
            if codebook is None:
                raise InvalidArgumentError("Invalid RVQ index or entry.")
            index = indices[stage]
            if index == SKIP:
                continue
            if index < 0 or index >= len(codebook) or codebook[index] is None or len(codebook[index]) != dimension:
                raise InvalidArgumentError("Invalid RVQ index or entry.")
            entry = codebook[index]
            for axis in range(dimension):
                reconstruction[axis] += entry[axis]
        return tuple(reconstruction)


FactorizedRvq.Result = Result  # type: ignore[attr-defined]
