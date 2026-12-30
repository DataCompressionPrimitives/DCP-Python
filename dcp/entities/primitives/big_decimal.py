"""Arbitrary precision decimal with fixed-width signed wire format."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal as PythonDecimal

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives.big_integer import BigInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True, eq=False)
class DecimalNumber:
    """An arbitrary precision decimal represented by an unscaled integer and scale."""

    unscaled_value: int
    scale: int

    def __post_init__(self) -> None:
        if self.scale < _INT32_MIN or self.scale > _INT32_MAX:
            raise InvalidArgumentError(f"Scale out of range. Scale: {self.scale}")

    @classmethod
    def zero(cls) -> DecimalNumber:
        return cls(0, 0)

    @classmethod
    def parse(cls, text: str) -> DecimalNumber:
        trimmed = text.strip()
        if trimmed == "":
            raise InvalidArgumentError("Decimal value must not be empty.")
        sign_negative = False
        rest = trimmed
        if rest.startswith("-"):
            sign_negative = True
            rest = rest[1:]
        elif rest.startswith("+"):
            rest = rest[1:]
        exponent = 0
        exponent_index = -1
        for index, char in enumerate(rest):
            if char in "eE":
                exponent_index = index
                break
        if exponent_index >= 0:
            exponent_text = rest[exponent_index + 1 :]
            rest = rest[:exponent_index]
            exponent = _parse_exponent(exponent_text, text)
        if "." in rest:
            integer_part, fraction_part = rest.split(".", 1)
        else:
            integer_part, fraction_part = rest, ""
        if integer_part == "" and fraction_part == "":
            raise InvalidArgumentError(f"Invalid decimal value: {text}")
        if not _all_ascii_digits(integer_part) or not _all_ascii_digits(fraction_part):
            raise InvalidArgumentError(f"Invalid decimal value: {text}")
        digits = integer_part + fraction_part
        if digits == "":
            digits = "0"
        magnitude = int(digits)
        unscaled_value = -magnitude if sign_negative else magnitude
        scale = len(fraction_part) - exponent
        return cls(unscaled_value, scale)

    @classmethod
    def from_decimal(cls, value: PythonDecimal) -> DecimalNumber:
        if not value.is_finite():
            raise InvalidArgumentError(f"Invalid decimal value: {value}")
        sign, digits, exponent = value.as_tuple()
        if not isinstance(exponent, int):
            raise InvalidArgumentError(f"Invalid decimal value: {value}")
        magnitude = 0
        for digit in digits:
            magnitude = magnitude * 10 + digit
        unscaled_value = -magnitude if sign else magnitude
        return cls(unscaled_value, -exponent)

    def to_decimal(self) -> PythonDecimal:
        negative = self.unscaled_value < 0
        digits = tuple(int(char) for char in str(abs(self.unscaled_value)))
        return PythonDecimal((1 if negative else 0, digits, -self.scale))

    def to_plain_string(self) -> str:
        negative = self.unscaled_value < 0
        digits = str(abs(self.unscaled_value))
        sign_prefix = "-" if negative else ""
        if self.scale == 0:
            return f"{sign_prefix}{digits}"
        if self.scale < 0:
            return f"{sign_prefix}{digits}{'0' * (-self.scale)}"
        if len(digits) <= self.scale:
            zeros = "0" * (self.scale - len(digits))
            return f"{sign_prefix}0.{zeros}{digits}"
        split = len(digits) - self.scale
        return f"{sign_prefix}{digits[:split]}.{digits[split:]}"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DecimalNumber):
            return self.unscaled_value == other.unscaled_value and self.scale == other.scale
        if isinstance(other, PythonDecimal):
            if not other.is_finite():
                return False
            converted = DecimalNumber.from_decimal(other)
            return self == converted
        if isinstance(other, bool):
            return False
        if isinstance(other, int):
            return self.scale == 0 and self.unscaled_value == other
        return False

    def __hash__(self) -> int:
        return hash((self.unscaled_value, self.scale))

    def __str__(self) -> str:
        return self.to_plain_string()

    def __repr__(self) -> str:
        return f"DecimalNumber({self.unscaled_value}, {self.scale})"


def _all_ascii_digits(text: str) -> bool:
    return all("0" <= char <= "9" for char in text)


def _parse_exponent(text: str, full_text: str) -> int:
    if text == "":
        raise InvalidArgumentError(f"Invalid decimal exponent: {full_text}")
    sign = 1
    digits = text
    if digits[0] in "+-":
        if digits[0] == "-":
            sign = -1
        digits = digits[1:]
    if digits == "" or not _all_ascii_digits(digits):
        raise InvalidArgumentError(f"Invalid decimal exponent: {full_text}")
    exponent = int(digits) * sign
    if exponent < _INT32_MIN or exponent > _INT32_MAX:
        raise InvalidArgumentError(f"Invalid decimal exponent: {full_text}")
    return exponent


class BigDecimal(BitStreamSerializable):
    """A decimal encoded as signed unscaled value then signed scale."""

    __slots__ = ("_decimal_value", "_scale_bits", "_value_bits")

    def __init__(
        self,
        decimal_value: DecimalNumber | PythonDecimal | str | int | None,
        value_bits: int,
        scale_bits: int | None = None,
    ) -> None:
        if scale_bits is None:
            if decimal_value is None:
                raise InvalidArgumentError("Value must not be null.")
            if not isinstance(decimal_value, int) or isinstance(decimal_value, bool):
                raise InvalidArgumentError("Scale size must be at least 1. Size: None")
            scale_bits = value_bits
            value_bits = decimal_value
            decimal_value = DecimalNumber.zero()
        if decimal_value is None:
            raise InvalidArgumentError("Value must not be null.")
        if isinstance(decimal_value, DecimalNumber):
            number = decimal_value
        elif isinstance(decimal_value, PythonDecimal):
            number = DecimalNumber.from_decimal(decimal_value)
        elif isinstance(decimal_value, str):
            number = DecimalNumber.parse(decimal_value)
        elif isinstance(decimal_value, bool):
            raise InvalidArgumentError("Unsupported decimal value.")
        elif isinstance(decimal_value, int):
            number = DecimalNumber(decimal_value, 0)
        else:
            raise InvalidArgumentError("Unsupported decimal value.")
        if value_bits < 1:
            raise InvalidArgumentError(f"Value size must be at least 1. Size: {value_bits}")
        if scale_bits < 1:
            raise InvalidArgumentError(f"Scale size must be at least 1. Size: {scale_bits}")
        unscaled_value = number.unscaled_value
        if abs(unscaled_value).bit_length() > value_bits - 1:
            raise InvalidArgumentError(
                f"Unscaled value does not fit in given size. Value: {unscaled_value} Size: {value_bits}"
            )
        scale = number.scale
        if abs(scale).bit_length() > scale_bits - 1:
            raise InvalidArgumentError(f"Scale does not fit in given size. Scale: {scale} Size: {scale_bits}")
        self._decimal_value = number
        self._value_bits = value_bits
        self._scale_bits = scale_bits

    @classmethod
    def with_sizes(cls, value_bits: int, scale_bits: int) -> BigDecimal:
        return cls(DecimalNumber.zero(), value_bits, scale_bits)

    @property
    def value(self) -> DecimalNumber:
        return self._decimal_value

    @property
    def value_bits(self) -> int:
        return self._value_bits

    @property
    def scale_bits(self) -> int:
        return self._scale_bits

    @property
    def size_in_bits(self) -> int:
        return self._value_bits + self._scale_bits

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        value_bits: int,
        scale_bits: int,
    ) -> BigDecimal:
        cls(DecimalNumber.zero(), value_bits, scale_bits)
        unscaled_value = BigInteger.read_from(bit_input_stream, value_bits).value
        scale_value = BigInteger.read_from(bit_input_stream, scale_bits).value
        if scale_value < _INT32_MIN or scale_value > _INT32_MAX:
            raise InvalidArgumentError(f"Decoded scale out of range. Scale: {scale_value}")
        return cls(DecimalNumber(unscaled_value, scale_value), value_bits, scale_bits)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        BigInteger(self._decimal_value.unscaled_value, self._value_bits).write_to(bit_output_stream)
        BigInteger(self._decimal_value.scale, self._scale_bits).write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BigDecimal):
            return self._decimal_value == other._decimal_value
        if isinstance(other, (DecimalNumber, PythonDecimal)):
            return self._decimal_value == other
        return False

    def __hash__(self) -> int:
        return hash(self._decimal_value)

    def __str__(self) -> str:
        return str(self._decimal_value)

    def __repr__(self) -> str:
        return f"BigDecimal({self._decimal_value!r}, {self._value_bits}, {self._scale_bits})"


__all__ = ["BigDecimal", "DecimalNumber"]
