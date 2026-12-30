"""Contract for values serialized to and from DCP bit streams."""

from __future__ import annotations

from abc import ABC, abstractmethod

from dcp.io import BitOutputStream


class BitStreamSerializable(ABC):
    """A value that can be written to a bit stream."""

    @abstractmethod
    def write_to(self, output: BitOutputStream) -> None:
        """Serialize this value to ``output``."""
