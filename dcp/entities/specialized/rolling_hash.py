"""Polynomial rolling hash over fixed-size byte windows."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError
from dcp.util import to_signed_64


class RollingHash:
    """A 64-bit wrapping polynomial rolling hash with Java-compatible values."""

    def __init__(self, window_size: int, base: int) -> None:
        if window_size < 1:
            raise InvalidArgumentError(f"Window size must be positive: {window_size}")
        if base <= 1:
            raise InvalidArgumentError(f"Hash base must be greater than one: {base}")
        self._window_size = window_size
        self._base = base
        power = 1
        for _ in range(window_size - 1):
            power = to_signed_64(power * base)
        self._base_power = power
        self._hash = 0

    @property
    def window_size(self) -> int:
        """Return the configured window size in bytes."""

        return self._window_size

    @property
    def value(self) -> int:
        """Return the current signed 64-bit hash value."""

        return self._hash

    def reset(self) -> None:
        """Reset the hash to zero."""

        self._hash = 0

    def append(self, value: int) -> int:
        """Append a byte to the window and return the updated hash."""

        self._hash = to_signed_64(self._hash * self._base + (value & 0xFF))
        return self._hash

    def slide(self, outgoing: int, incoming: int) -> int:
        """Remove the outgoing byte, append the incoming byte and return the hash."""

        self._hash = to_signed_64((self._hash - (outgoing & 0xFF) * self._base_power) * self._base + (incoming & 0xFF))
        return self._hash


__all__ = ["RollingHash"]
