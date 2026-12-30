"""Top-k sparse delta encoding with an error-feedback residual."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from dcp.entities.lossy._numeric import to_f32
from dcp.errors import InvalidArgumentError


class TopKSparseDeltaCodec:
    """Select the top-k largest gradient entries and expose the residual."""

    @dataclass(frozen=True)
    class Result:
        """Immutable sparse update plus dense residual."""

        length: int
        indices: tuple[int, ...]
        values: tuple[float, ...]
        residual: tuple[float, ...]

    @staticmethod
    def encode(gradient: Sequence[float], top_k: int) -> TopKSparseDeltaCodec.Result:
        if gradient is None:
            raise InvalidArgumentError("Gradient must not be null.")
        if top_k < 0 or top_k > len(gradient):
            raise InvalidArgumentError(f"Top-k out of range. k: {top_k} Size: {len(gradient)}")
        float_gradient = [to_f32(float(value)) for value in gradient]
        residual = list(float_gradient)
        indices = [0] * top_k
        values = [0.0] * top_k
        selected = [False] * len(float_gradient)
        for slot in range(top_k):
            best = -1
            best_abs = 0.0
            for index, value in enumerate(float_gradient):
                if selected[index]:
                    continue
                magnitude = abs(value)
                if best < 0 or magnitude > best_abs:
                    best_abs = magnitude
                    best = index
            if best < 0:
                raise InvalidArgumentError("Top-k selection could not find an entry.")
            selected[best] = True
            indices[slot] = best
            values[slot] = float_gradient[best]
            residual[best] = 0.0
        return TopKSparseDeltaCodec.Result(
            length=len(float_gradient),
            indices=tuple(indices),
            values=tuple(values),
            residual=tuple(residual),
        )

    @staticmethod
    def decode(result: TopKSparseDeltaCodec.Result) -> list[float]:
        if result is None:
            raise InvalidArgumentError("Result must not be null.")
        dense = [0.0] * result.length
        for slot, index in enumerate(result.indices):
            dense[index] = result.values[slot]
        return dense
