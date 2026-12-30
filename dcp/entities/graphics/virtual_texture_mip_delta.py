"""XOR mip-level deltas for virtual-texture pages."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError


class VirtualTextureMipDelta:
    """Stateless XOR delta helpers for equal-length mip levels."""

    @staticmethod
    def _validate(first: bytes, second: bytes) -> None:
        if first is None or second is None:
            raise InvalidArgumentError("Mip arrays must not be null.")
        if len(first) != len(second):
            raise InvalidArgumentError("Mip arrays must have equal lengths.")

    @staticmethod
    def delta(parent_mip: bytes, child_mip: bytes) -> bytes:
        """Return the XOR delta between two mip levels."""

        VirtualTextureMipDelta._validate(parent_mip, child_mip)
        return bytes(a ^ b for a, b in zip(parent_mip, child_mip))

    @staticmethod
    def apply(parent_mip: bytes, delta: bytes) -> bytes:
        """Apply an XOR delta to a parent mip level."""

        return VirtualTextureMipDelta.delta(parent_mip, delta)
