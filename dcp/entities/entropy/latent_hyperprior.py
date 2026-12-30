"""Lightweight Laplace latent hyperprior side information."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from dcp.entities.bit import BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


def write_double(output: BitOutputStream, value: float) -> None:
    """Write an IEEE-754 double as big-endian bits."""

    output.write_bytes(struct.pack(">d", value))


def read_double(input_stream: BitInputStream) -> float:
    """Read an IEEE-754 double from big-endian bits."""

    return float(struct.unpack(">d", input_stream.read_bytes(8))[0])


@dataclass(frozen=True)
class LatentHyperprior(BitStreamSerializable):
    """Scale of a Laplace latent residual model."""

    scale: float

    def __post_init__(self) -> None:
        if not (self.scale > 0.0) or math.isinf(self.scale) or math.isnan(self.scale):
            raise InvalidArgumentError("Hyperprior scale must be positive and finite.")

    def write_to(self, output: BitOutputStream) -> None:
        write_double(output, self.scale)

    @classmethod
    def read_from(cls, input_stream: BitInputStream) -> LatentHyperprior:
        return cls(read_double(input_stream))
