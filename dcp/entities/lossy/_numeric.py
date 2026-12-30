"""Java-compatible numeric helpers: rounding, min/max, float32 casting and bit access."""

from __future__ import annotations

import math
import struct

from dcp.entities.constants import MASK_64

_LONG_MAX = (1 << 63) - 1
_LONG_MIN = -(1 << 63)
_LONG_MAX_AS_DOUBLE = 9223372036854775808.0
_INT_MAX = (1 << 31) - 1
_INT_MIN = -(1 << 31)
_INT_MAX_AS_FLOAT = 2147483648.0


def java_round_double(value: float) -> int:
    """Java ``Math.round(double)``: half towards positive infinity, NaN to zero."""

    if math.isnan(value):
        return 0
    if value >= _LONG_MAX_AS_DOUBLE:
        return _LONG_MAX
    if value <= -_LONG_MAX_AS_DOUBLE:
        return _LONG_MIN
    floor = math.floor(value)
    return floor + 1 if value - floor >= 0.5 else floor


def java_round_float(value: float) -> int:
    """Java ``Math.round(float)``: half towards positive infinity on a float32 value."""

    if math.isnan(value):
        return 0
    if value >= _INT_MAX_AS_FLOAT:
        return _INT_MAX
    if value <= -_INT_MAX_AS_FLOAT:
        return _INT_MIN
    floor = math.floor(value)
    return floor + 1 if value - floor >= 0.5 else floor


def java_min_f64(first: float, second: float) -> float:
    """Java ``Math.min(double, double)`` semantics."""

    if math.isnan(first) or math.isnan(second):
        return math.nan
    if first == 0.0 and second == 0.0:
        if math.copysign(1.0, first) < 0.0 or math.copysign(1.0, second) < 0.0:
            return -0.0
        return 0.0
    return first if first < second else second


def java_max_f64(first: float, second: float) -> float:
    """Java ``Math.max(double, double)`` semantics."""

    if math.isnan(first) or math.isnan(second):
        return math.nan
    if first == 0.0 and second == 0.0:
        if math.copysign(1.0, first) > 0.0 or math.copysign(1.0, second) > 0.0:
            return 0.0
        return -0.0
    return first if first > second else second


def java_max_f32(first: float, second: float) -> float:
    """Java ``Math.max(float, float)`` semantics on float32 values."""

    if math.isnan(first) or math.isnan(second):
        return math.nan
    if first == 0.0 and second == 0.0:
        if math.copysign(1.0, first) > 0.0 or math.copysign(1.0, second) > 0.0:
            return 0.0
        return -0.0
    return first if first > second else second


def to_f32(value: float) -> float:
    """Round a Python double to the nearest IEEE-754 single-precision value."""

    if math.isnan(value) or math.isinf(value):
        return value
    try:
        return float(struct.unpack(">f", struct.pack(">f", value))[0])
    except OverflowError:
        return math.inf if value > 0.0 else -math.inf


def double_raw_bits(value: float) -> int:
    """Return the raw 64-bit pattern of a double as an unsigned integer."""

    return int(struct.unpack(">Q", struct.pack(">d", value))[0])


def float_raw_bits(value: float) -> int:
    """Return the raw 32-bit pattern of a float32 value as a signed integer."""

    rounded = to_f32(value)
    return int(struct.unpack(">i", struct.pack(">f", rounded))[0])


def java_exp(value: float) -> float:
    """Java ``Math.exp``: overflow yields positive infinity instead of raising."""

    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def java_pow(base: float, exponent: int) -> float:
    """Java ``Math.pow`` for the non-negative integer exponents used by DCP."""

    try:
        return math.pow(base, exponent)
    except OverflowError:
        return math.inf


def to_int32(value: int) -> int:
    """Narrow a Python integer to Java's wrapping signed 32-bit ``int``."""

    low = value & 0xFFFFFFFF
    return low - (1 << 32) if low >= (1 << 31) else low


def to_signed_long(value: int) -> int:
    """Interpret the low 64 bits as a signed long."""

    value &= MASK_64
    return value - (1 << 64) if value >= (1 << 63) else value
