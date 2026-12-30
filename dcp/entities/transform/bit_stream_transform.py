"""Invertible bit-stream transform contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from dcp.io import BitInputStream, BitOutputStream

H = TypeVar("H")


class BitStreamTransform(ABC, Generic[H]):
    """Invertible bit-stream pre-/post-filter stage."""

    @abstractmethod
    def forward(self, output: BitOutputStream, input: BitInputStream, hint: H) -> None:
        """Transform ``input`` into ``output``."""

    @abstractmethod
    def inverse(self, output: BitOutputStream, input: BitInputStream, hint: H) -> None:
        """Invert :meth:`forward` and restore the original stream."""
