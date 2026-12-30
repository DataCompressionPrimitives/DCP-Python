"""Entropy models, frequency tables and arithmetic coding support."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dcp.entities.entropy.adaptive_frequency_model import AdaptiveFrequencyModel
from dcp.entities.entropy.ans_frequency_table import AnsFrequencyTable
from dcp.entities.entropy.arithmetic_coding_engine import (
    ArithmeticCodingEngine,
    Decoder,
    Encoder,
)
from dcp.entities.entropy.laplace_latent_entropy_model import LaplaceLatentEntropyModel
from dcp.entities.entropy.latent_entropy_model import LatentEntropyModel
from dcp.entities.entropy.latent_hyperprior import LatentHyperprior
from dcp.entities.entropy.latent_residual_codec import LatentResidualCodec

if TYPE_CHECKING:
    from dcp.entities.entropy.entropy_util import EntropyUtil


def __getattr__(name: str) -> Any:
    if name == "EntropyUtil":
        from dcp.entities.entropy.entropy_util import EntropyUtil

        return EntropyUtil
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AdaptiveFrequencyModel",
    "AnsFrequencyTable",
    "ArithmeticCodingEngine",
    "Decoder",
    "Encoder",
    "EntropyUtil",
    "LaplaceLatentEntropyModel",
    "LatentEntropyModel",
    "LatentHyperprior",
    "LatentResidualCodec",
]
