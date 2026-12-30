"""DCP error types.

Errors subclass the closest Python built-in so callers can catch either the
DCP-specific type or the familiar standard exception.
"""

from __future__ import annotations


class DcpError(Exception):
    """Base class for DCP-Python errors."""


class InvalidArgumentError(DcpError, ValueError):
    """Raised when a value, option or hint is invalid."""


class IndexOutOfBoundsError(DcpError, IndexError):
    """Raised when an index or range is outside its container."""


class InvalidStateError(DcpError, RuntimeError):
    """Raised when a stream or codec cannot continue in its current state."""
