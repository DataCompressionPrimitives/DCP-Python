"""Laplace-style latent entropy model whose scale comes from a hyperprior."""

from __future__ import annotations

import math
from typing import Union

from dcp.entities.entropy.latent_entropy_model import LatentEntropyModel
from dcp.entities.entropy.latent_hyperprior import LatentHyperprior
from dcp.errors import InvalidArgumentError


class LaplaceLatentEntropyModel(LatentEntropyModel):
    """Laplace probability model ``exp(-symbol / scale)`` over an alphabet."""

    def __init__(
        self,
        alphabet_size: int,
        scale: Union[float, LatentHyperprior, None],
    ) -> None:
        if isinstance(scale, LatentHyperprior):
            resolved_scale = scale.scale
        elif scale is None:
            resolved_scale = math.nan
        else:
            resolved_scale = float(scale)
        if alphabet_size < 1:
            raise InvalidArgumentError("Alphabet size must be positive.")
        if not (resolved_scale > 0.0) or math.isinf(resolved_scale) or math.isnan(resolved_scale):
            raise InvalidArgumentError("Scale must be positive and finite.")
        self._alphabet_size = alphabet_size
        self._scale = resolved_scale

    @classmethod
    def with_hyperprior(
        cls,
        alphabet_size: int,
        hyperprior: Union[LatentHyperprior, None],
    ) -> LaplaceLatentEntropyModel:
        return cls(alphabet_size, hyperprior)

    @property
    def alphabet_size(self) -> int:
        return self._alphabet_size

    @property
    def scale(self) -> float:
        return self._scale

    def probability(self, symbol: int) -> float:
        if symbol < 0 or symbol >= self._alphabet_size:
            return 0.0
        return math.exp(-symbol / self._scale)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LaplaceLatentEntropyModel):
            return NotImplemented
        return self._alphabet_size == other._alphabet_size and self._scale == other._scale

    def __repr__(self) -> str:
        return f"LaplaceLatentEntropyModel(alphabet_size={self._alphabet_size}, scale={self._scale})"
