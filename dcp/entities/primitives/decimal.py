"""IEEE-754 floating-point bit-stream primitive with explicit formats."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.constants import MASK_64
from dcp.entities.entropy.entropy_util import EntropyUtil
from dcp.entities.primitives.boolean import Boolean
from dcp.entities.primitives.unsigned_integer import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import to_unsigned_64


class DecimalFormat(Enum):
    """IEEE-754 binary layout with sign, exponent and mantissa widths."""

    IEEE_754_HALF_16 = (1, 5, 10)
    BFLOAT_16 = (1, 8, 7)
    IEEE_754_FLOAT_32 = (1, 8, 23)
    IEEE_754_DOUBLE_64 = (1, 11, 52)
    IEEE_754_QUADRUPLE_128 = (1, 15, 112)
    IEEE_754_OCTUPLE_256 = (1, 19, 236)

    sign_bits: int
    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int

    def __init__(self, sign_bits: int, exponent_bits: int, mantissa_bits: int) -> None:
        self.sign_bits = sign_bits
        self.exponent_bits = exponent_bits
        self.mantissa_bits = mantissa_bits
        self.exponent_bias = (1 << (self.exponent_bits - 1)) - 1

    def __str__(self) -> str:
        return (
            f"{self.name} SignBits: {self.sign_bits} ExponentBits: {self.exponent_bits}, "
            f"MantissaBits: {self.mantissa_bits}"
        )


@dataclass(frozen=True)
class DecimalIntegral:
    """The sign, exponent and mantissa fields of a formatted decimal value."""

    is_negative: bool = False
    exponent_value: int = 0
    mantissa_value: int = 0
    format: DecimalFormat = DecimalFormat.IEEE_754_DOUBLE_64

    @classmethod
    def from_bits(cls, long_value: int, format: DecimalFormat) -> DecimalIntegral:
        exponent_mask = EntropyUtil.find_maximum_value_representible(format.exponent_bits)
        mantissa_mask = EntropyUtil.find_maximum_value_representible(format.mantissa_bits)
        bits = to_unsigned_64(long_value)
        is_negative = ((bits >> (format.exponent_bits + format.mantissa_bits)) & 1) == 1
        exponent_value = (bits >> format.mantissa_bits) & exponent_mask
        mantissa_value = bits & mantissa_mask
        return cls(is_negative, exponent_value, mantissa_value, format)

    @classmethod
    def from_long_bits(cls, long_value: int, format: DecimalFormat) -> DecimalIntegral:
        return cls.from_bits(long_value, format)

    @classmethod
    def from_double(cls, double_value: float) -> DecimalIntegral:
        bits = struct.unpack(">Q", struct.pack(">d", double_value))[0]
        return cls.from_bits(bits, DecimalFormat.IEEE_754_DOUBLE_64)

    @classmethod
    def from_float(cls, float_value: float) -> DecimalIntegral:
        try:
            bits = struct.unpack(">I", struct.pack(">f", float_value))[0]
        except OverflowError:
            bits = 0xFF800000 if math.copysign(1.0, float_value) < 0 else 0x7F800000
        return cls.from_bits(bits, DecimalFormat.IEEE_754_FLOAT_32)

    def __str__(self) -> str:
        sign = "-" if self.is_negative else "+"
        return f"Sign: {sign} Exponent: {self.exponent_value} Mantissa: {self.mantissa_value} Format: {self.format}"


def _float_equal(left: float, right: float) -> bool:
    if math.isnan(left) and math.isnan(right):
        return True
    if math.isnan(left) or math.isnan(right):
        return False
    if left == 0.0 and right == 0.0:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    return left == right


class IntegralDecimal:
    """Decoded numeric value for formats that map to a Python float."""

    __slots__ = ("_decimal_integral", "_value")

    def __init__(self, decimal_integral: DecimalIntegral | None = None) -> None:
        if decimal_integral is None:
            decimal_integral = DecimalIntegral()
        self._decimal_integral = decimal_integral
        if decimal_integral.format is DecimalFormat.IEEE_754_DOUBLE_64:
            self._value: float | None = self.get_double_value(decimal_integral)
        elif decimal_integral.format is DecimalFormat.IEEE_754_FLOAT_32:
            self._value = self.get_float_value(decimal_integral)
        else:
            self._value = None

    @staticmethod
    def get_float_value(decimal_integral: DecimalIntegral) -> float:
        format = decimal_integral.format
        if format is not DecimalFormat.IEEE_754_FLOAT_32:
            raise InvalidArgumentError("Decoded decimal format does not have a float value.")
        int_value_raw = 0
        if decimal_integral.is_negative:
            int_value_raw |= 1 << (format.mantissa_bits + format.exponent_bits)
        int_value_raw |= decimal_integral.exponent_value << format.mantissa_bits
        int_value_raw |= decimal_integral.mantissa_value
        return float(struct.unpack(">f", struct.pack(">I", int_value_raw & 0xFFFFFFFF))[0])

    @staticmethod
    def get_double_value(decimal_integral: DecimalIntegral) -> float:
        format = decimal_integral.format
        if format is not DecimalFormat.IEEE_754_DOUBLE_64:
            raise InvalidArgumentError("Decoded decimal format does not have a double value.")
        long_value_raw = 0
        if decimal_integral.is_negative:
            long_value_raw |= 1 << (format.mantissa_bits + format.exponent_bits)
        long_value_raw |= decimal_integral.exponent_value << format.mantissa_bits
        long_value_raw |= decimal_integral.mantissa_value
        return float(struct.unpack(">d", struct.pack(">Q", long_value_raw & MASK_64))[0])

    @property
    def decimal_integral(self) -> DecimalIntegral:
        return self._decimal_integral

    @property
    def value(self) -> float | None:
        return self._value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, IntegralDecimal):
            if self._value is not None and other._value is not None:
                return _float_equal(self._value, other._value)
            return self._decimal_integral == other._decimal_integral
        if self._value is not None and isinstance(other, (int, float)) and not isinstance(other, bool):
            return _float_equal(self._value, float(other))
        return self._decimal_integral == other

    def __hash__(self) -> int:
        return hash(self._decimal_integral)

    def __str__(self) -> str:
        if self._value is not None:
            return str(self._value)
        return str(self._decimal_integral)

    def __repr__(self) -> str:
        return f"IntegralDecimal({self._decimal_integral!r})"


class Decimal(BitStreamSerializable):
    """An IEEE-754 floating-point value with a selectable wire format."""

    __slots__ = ("_decimal_integral",)

    def __init__(self, value: DecimalIntegral | float | int = 0.0) -> None:
        if isinstance(value, DecimalIntegral):
            self._decimal_integral = value
        elif isinstance(value, bool):
            raise InvalidArgumentError("Unsupported Numeric Object Type.")
        elif isinstance(value, (int, float)):
            self._decimal_integral = DecimalIntegral.from_double(float(value))
        else:
            raise InvalidArgumentError("Unsupported Numeric Object Type.")

    @classmethod
    def from_double(cls, value: float) -> Decimal:
        return cls(DecimalIntegral.from_double(value))

    @classmethod
    def from_float(cls, value: float) -> Decimal:
        return cls(DecimalIntegral.from_float(value))

    @property
    def decimal_integral(self) -> DecimalIntegral:
        return self._decimal_integral

    @property
    def format(self) -> DecimalFormat:
        return self._decimal_integral.format

    @property
    def value(self) -> float | None:
        return IntegralDecimal(self._decimal_integral).value

    def double_value(self) -> float:
        value = IntegralDecimal(self._decimal_integral).value
        if value is not None:
            return value
        raise InvalidArgumentError("Decoded decimal format does not have a double value.")

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        format: DecimalFormat = DecimalFormat.IEEE_754_DOUBLE_64,
    ) -> Decimal:
        is_negative = Boolean.read_from(bit_input_stream).value
        exponent_value = UnsignedInteger.read_from(bit_input_stream, format.exponent_bits).value
        mantissa_value = UnsignedInteger.read_from(bit_input_stream, format.mantissa_bits).value
        return cls(DecimalIntegral(is_negative, exponent_value, mantissa_value, format))

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        decimal_integral = self._decimal_integral
        format = decimal_integral.format
        Boolean(decimal_integral.is_negative).write_to(bit_output_stream)
        UnsignedInteger(decimal_integral.exponent_value, format.exponent_bits).write_to(bit_output_stream)
        UnsignedInteger(decimal_integral.mantissa_value, format.mantissa_bits).write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Decimal):
            return self._decimal_integral == other._decimal_integral
        if isinstance(other, DecimalIntegral):
            return self._decimal_integral == other
        if isinstance(other, IntegralDecimal):
            return IntegralDecimal(self._decimal_integral) == other
        if isinstance(other, bool):
            return False
        if isinstance(other, (int, float)):
            value = IntegralDecimal(self._decimal_integral).value
            if value is None:
                return False
            return _float_equal(value, float(other))
        return False

    def __hash__(self) -> int:
        return hash(self._decimal_integral)

    def __str__(self) -> str:
        return str(IntegralDecimal(self._decimal_integral))

    def __repr__(self) -> str:
        return f"Decimal({self._decimal_integral!r})"


__all__ = ["Decimal", "DecimalFormat", "DecimalIntegral", "IntegralDecimal"]
