"""SplitMix64 mixing helpers with Java-compatible 64-bit semantics."""

from __future__ import annotations

from dcp.entities.constants import MASK_64
from dcp.errors import InvalidArgumentError
from dcp.util.bit_util import to_signed_64, to_unsigned_64

GAMMA = 0x9E3779B97F4A7C15
_MIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
_MIX_MULTIPLIER_2 = 0x94D049BB133111EB
_UNIT_DOUBLE_SCALE = 1.0 / 9007199254740992.0


def mix(value: int) -> int:
    """Return the SplitMix64 output for ``value`` as a signed 64-bit integer."""

    value = (value + GAMMA) & MASK_64
    value = ((value ^ (value >> 30)) * _MIX_MULTIPLIER_1) & MASK_64
    value = ((value ^ (value >> 27)) * _MIX_MULTIPLIER_2) & MASK_64
    return to_signed_64(value ^ (value >> 31))


def unit_double(state: int) -> float:
    """Map a 64-bit state to a double in ``[0, 1)``."""

    return float(to_unsigned_64(state) >> 11) * _UNIT_DOUBLE_SCALE


def bounded_int(state: int, bound: int) -> int:
    """Return a deterministic value in ``[0, bound)`` from a 64-bit state."""

    if bound <= 0:
        raise InvalidArgumentError("Bound must be positive.")
    return to_unsigned_64(state) % bound
