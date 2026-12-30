"""Abstract entropy model for quantized latent residuals."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LatentEntropyModel(ABC):
    """Interface for latent-symbol probability models."""

    @property
    @abstractmethod
    def alphabet_size(self) -> int:
        """Number of symbols in the model alphabet."""

    @abstractmethod
    def probability(self, symbol: int) -> float:
        """Return the unnormalized probability of ``symbol``."""

    def __len__(self) -> int:
        return self.alphabet_size
