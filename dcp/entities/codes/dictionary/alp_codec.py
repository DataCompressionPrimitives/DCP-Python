"""Adaptive Lossless floating-Point (ALP) codec."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

from dcp.entities.bit import Bit, BitStreamCodecSupport
from dcp.entities.constants import BITS_IN_A_BYTE, BITS_IN_A_LONG, BITS_IN_AN_INT, MASK_64
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import zigzag_decode, zigzag_encode

_MAXIMUM_DECIMAL_EXPONENT = 18
_LONG_MIN = -(1 << 63)
_LONG_MAX = (1 << 63) - 1
_MASK_32 = 0xFFFFFFFF
_FLOAT_STRUCT = struct.Struct(">f")
_FLOAT_BITS_STRUCT = struct.Struct(">I")
_DOUBLE_STRUCT = struct.Struct(">d")
_DOUBLE_BITS_STRUCT = struct.Struct(">Q")


def _signed_int32(value: int) -> int:
    masked = value & _MASK_32
    return masked - (1 << 32) if masked >= (1 << 31) else masked


def _float32_to_float(value: float) -> float:
    try:
        return float(_FLOAT_STRUCT.unpack(_FLOAT_STRUCT.pack(value))[0])
    except (OverflowError, struct.error) as exc:
        raise InvalidArgumentError(f"Value cannot be represented as a 32-bit float: {value}") from exc


def _float32_bits(value: float) -> int:
    return int(_FLOAT_BITS_STRUCT.unpack(_FLOAT_STRUCT.pack(value))[0])


def _double_bits(value: float) -> int:
    return int(_DOUBLE_BITS_STRUCT.unpack(_DOUBLE_STRUCT.pack(value))[0])


def _java_round(value: float) -> int:
    if math.isnan(value):
        return 0
    if math.isinf(value):
        return _LONG_MAX if value > 0 else _LONG_MIN
    floor_value = math.floor(value)
    rounded = floor_value + 1 if value - floor_value >= 0.5 else floor_value
    if rounded >= _LONG_MAX:
        return _LONG_MAX
    if rounded <= _LONG_MIN:
        return _LONG_MIN
    return int(rounded)


def _choose_exponent_doubles(values: Sequence[float]) -> int:
    best_exponent = 0
    best_fits = -1
    for exponent in range(_MAXIMUM_DECIMAL_EXPONENT + 1):
        scale = math.pow(10.0, exponent)
        fits = sum(1 for value in values if _fits_double(value, scale))
        if fits > best_fits:
            best_fits = fits
            best_exponent = exponent
    return best_exponent


def _choose_exponent_floats(values: Sequence[float]) -> int:
    best_exponent = 0
    best_fits = -1
    for exponent in range(_MAXIMUM_DECIMAL_EXPONENT + 1):
        scale = math.pow(10.0, exponent)
        fits = sum(1 for value in values if _fits_float(value, scale))
        if fits > best_fits:
            best_fits = fits
            best_exponent = exponent
    return best_exponent


def _fits_double(value: float, scale: float) -> bool:
    if not math.isfinite(value):
        return False
    scaled = value * scale
    if not math.isfinite(scaled) or abs(scaled) >= 9.0e18:
        return False
    rounded = _java_round(scaled)
    if rounded == _LONG_MAX or rounded == _LONG_MIN:
        return False
    return _double_bits(float(rounded) / scale) == _double_bits(value)


def _fits_float(value: float, scale: float) -> bool:
    if not math.isfinite(value):
        return False
    scaled = value * scale
    if not math.isfinite(scaled) or abs(scaled) >= 9.0e18:
        return False
    rounded = _java_round(scaled)
    if rounded == _LONG_MAX or rounded == _LONG_MIN:
        return False
    try:
        reconstructed = _float32_to_float(float(rounded) / scale)
    except InvalidArgumentError:
        return False
    return _float32_bits(reconstructed) == _float32_bits(value)


class AlpCodec:
    """Encode floating-point values using a decimal exponent with IEEE-754 fallback."""

    @staticmethod
    def write_doubles(output: BitOutputStream | None, values: Sequence[float] | None) -> None:
        if output is None or values is None:
            raise InvalidArgumentError("Output and values must not be null.")
        double_values = [float(value) for value in values]
        exponent = _choose_exponent_doubles(double_values)
        scale = math.pow(10.0, exponent)
        BitStreamCodecSupport.write_unsigned(output, len(double_values), BITS_IN_AN_INT)
        BitStreamCodecSupport.write_unsigned(output, exponent, BITS_IN_A_BYTE)
        for value in double_values:
            fits = _fits_double(value, scale)
            output.write_bit(Bit.TRUE if fits else Bit.FALSE)
            if fits:
                rounded = _java_round(value * scale)
                BitStreamCodecSupport.write_fixed_width(output, zigzag_encode(rounded), BITS_IN_A_LONG)
            else:
                BitStreamCodecSupport.write_fixed_width(output, _double_bits(value), BITS_IN_A_LONG)

    @staticmethod
    def read_doubles(input: BitInputStream | None) -> list[float]:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        count = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        if count < 0:
            raise InvalidArgumentError("Invalid ALP count.")
        exponent = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
        if exponent > _MAXIMUM_DECIMAL_EXPONENT:
            raise InvalidArgumentError(f"ALP exponent out of range: {exponent}")
        scale = math.pow(10.0, exponent)
        values: list[float] = []
        for _ in range(count):
            if bool(input.read_bit()):
                scaled = zigzag_decode(BitStreamCodecSupport.read_fixed_width(input, BITS_IN_A_LONG))
                values.append(float(scaled) / scale)
            else:
                bits = BitStreamCodecSupport.read_fixed_width(input, BITS_IN_A_LONG) & MASK_64
                values.append(float(_DOUBLE_STRUCT.unpack(_DOUBLE_BITS_STRUCT.pack(bits))[0]))
        return values

    @staticmethod
    def write_floats(output: BitOutputStream | None, values: Sequence[float] | None) -> None:
        if output is None or values is None:
            raise InvalidArgumentError("Output and values must not be null.")
        float_values = [_float32_to_float(float(value)) for value in values]
        exponent = _choose_exponent_floats(float_values)
        scale = math.pow(10.0, exponent)
        BitStreamCodecSupport.write_unsigned(output, len(float_values), BITS_IN_AN_INT)
        BitStreamCodecSupport.write_unsigned(output, exponent, BITS_IN_A_BYTE)
        for value in float_values:
            fits = _fits_float(value, scale)
            output.write_bit(Bit.TRUE if fits else Bit.FALSE)
            if fits:
                rounded = _java_round(value * scale)
                BitStreamCodecSupport.write_fixed_width(output, zigzag_encode(rounded), BITS_IN_A_LONG)
            else:
                BitStreamCodecSupport.write_fixed_width(output, _float32_bits(value), BITS_IN_AN_INT)

    @staticmethod
    def read_floats(input: BitInputStream | None) -> list[float]:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        count = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        if count < 0:
            raise InvalidArgumentError("Invalid ALP count.")
        exponent = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
        if exponent > _MAXIMUM_DECIMAL_EXPONENT:
            raise InvalidArgumentError(f"ALP exponent out of range: {exponent}")
        scale = math.pow(10.0, exponent)
        values: list[float] = []
        for _ in range(count):
            if bool(input.read_bit()):
                scaled = zigzag_decode(BitStreamCodecSupport.read_fixed_width(input, BITS_IN_A_LONG))
                values.append(_float32_to_float(scaled / scale))
            else:
                bits = BitStreamCodecSupport.read_fixed_width(input, BITS_IN_AN_INT) & _MASK_32
                values.append(float(_FLOAT_STRUCT.unpack(_FLOAT_BITS_STRUCT.pack(bits))[0]))
        return values
