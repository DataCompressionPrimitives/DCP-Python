"""Streaming codec contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from dcp.io import BitInputStream, BitOutputStream

H = TypeVar("H")


class BitStreamCodec(ABC, Generic[H]):
    """Transform values between a bit input stream and a bit output stream."""

    @abstractmethod
    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: H) -> None:
        """Encode values read from ``input`` and write the payload to ``output``."""

    @abstractmethod
    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: H) -> None:
        """Decode a payload from ``input`` and write restored values to ``output``."""


class BufferingBitStreamCodec(ABC):
    """Marker for codecs whose encoder buffers the hinted input."""
