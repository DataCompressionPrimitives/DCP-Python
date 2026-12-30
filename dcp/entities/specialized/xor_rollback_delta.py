"""XOR rollback-state deltas for fixed-size game state snapshots."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike


def delta(base: BytesLike | None, current: BytesLike | None) -> bytes:
    """Return the bytewise XOR delta between two equal-size state snapshots."""

    if base is None or current is None:
        raise InvalidArgumentError("State arrays must not be null.")
    if len(base) != len(current):
        raise InvalidArgumentError("Rollback state arrays must have equal lengths.")
    return bytes(base_value ^ current_value for base_value, current_value in zip(bytes(base), bytes(current)))


def apply(base: BytesLike | None, delta_bytes: BytesLike | None) -> bytes:
    """Apply an XOR delta to a base snapshot (XOR is its own inverse)."""

    return delta(base, delta_bytes)


__all__ = ["apply", "delta"]
