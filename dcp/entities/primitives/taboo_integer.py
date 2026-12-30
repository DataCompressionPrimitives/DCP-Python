"""Block Taboo-coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.entities.entropy.entropy_util import EntropyUtil
from dcp.entities.primitives.unsigned_integer import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _resolve_taboo_pattern(taboo_pattern: UnsignedInteger | int | None, base: int | None) -> UnsignedInteger:
    if taboo_pattern is not None and base is not None:
        raise InvalidArgumentError("Specify either taboo_pattern or base, not both.")
    raw: UnsignedInteger | int | None = taboo_pattern if taboo_pattern is not None else base
    if raw is None:
        raw = 2
    if isinstance(raw, UnsignedInteger):
        pattern = raw
    else:
        size = EntropyUtil.find_size_of_bits_to_hold(raw)
        pattern = UnsignedInteger(raw, size)
    if pattern.size_in_bits < 1:
        raise InvalidArgumentError(f"Taboo pattern must have at least one bit. Size: {pattern.size_in_bits}")
    return pattern


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


class TabooInteger(BitStreamSerializable):
    """Block Taboo-coded non-negative integer."""

    __slots__ = ("_taboo_pattern", "_value")

    def __init__(
        self,
        value: int = 0,
        taboo_pattern: UnsignedInteger | int | None = None,
        *,
        base: int | None = None,
    ) -> None:
        pattern = _resolve_taboo_pattern(taboo_pattern, base)
        _validate_value(value)
        self._value = value
        self._taboo_pattern = pattern

    @property
    def value(self) -> int:
        return self._value

    @property
    def taboo_pattern(self) -> UnsignedInteger:
        return self._taboo_pattern

    @property
    def size_in_bits(self) -> int:
        n = self._taboo_pattern.size_in_bits
        if self._value == 0:
            return n
        if n == 1:
            return self._value + 1
        digits = self._number_of_digits()
        return (digits + 1) * n

    @staticmethod
    def size_in_bits_for_value(
        value: int,
        taboo_pattern: UnsignedInteger | int | None = None,
        *,
        base: int | None = None,
    ) -> int:
        return TabooInteger(value, taboo_pattern, base=base).size_in_bits

    def _base_value(self) -> int:
        return (1 << self._taboo_pattern.size_in_bits) - 1

    def _number_of_digits(self) -> int:
        if self._value == 0:
            return 0
        base = self._base_value()
        base_val = 1
        next_pow = base
        digits = 1
        while True:
            if next_pow > _LONG_MAX - base_val or self._value < base_val + next_pow:
                break
            base_val += next_pow
            digits += 1
            if next_pow > _LONG_MAX // base:
                break
            next_pow *= base
        return digits

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        taboo_pattern: UnsignedInteger | int | None = None,
        *,
        base: int | None = None,
    ) -> TabooInteger:
        pattern = _resolve_taboo_pattern(taboo_pattern, base)
        n = pattern.size_in_bits
        taboo = pattern.value
        if n == 1:
            count = 0
            while int(bit_input_stream.read_bit()) != taboo:
                count += 1
                if count > _LONG_MAX:
                    raise InvalidArgumentError("Taboo value out of range.")
            return cls(count, pattern)
        base_value = (1 << n) - 1
        value = 0
        base_val = 0
        power = 1
        while True:
            chunk = read_unsigned_long(bit_input_stream, n)
            if chunk == taboo:
                break
            digit = chunk - 1 if chunk > taboo else chunk
            if value > _LONG_MAX // base_value:
                raise InvalidArgumentError("Value too large to decode.")
            product = value * base_value
            if digit > _LONG_MAX - product:
                raise InvalidArgumentError("Value too large to decode.")
            value = product + digit
            if power > _LONG_MAX - base_val:
                raise InvalidArgumentError("Value too large to decode.")
            base_val += power
            if power > _LONG_MAX // base_value:
                power = _LONG_MAX
            else:
                power *= base_value
        if base_val > _LONG_MAX - value:
            raise InvalidArgumentError("Value too large to decode.")
        return cls(value + base_val, pattern)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        n = self._taboo_pattern.size_in_bits
        taboo = self._taboo_pattern.value
        if n == 1:
            forbidden_bit = taboo == 1
            for _ in range(self._value):
                bit_output_stream.write_bit(Bit.TRUE if not forbidden_bit else Bit.FALSE)
            bit_output_stream.write_bit(Bit.TRUE if forbidden_bit else Bit.FALSE)
            return
        if self._value == 0:
            self._taboo_pattern.write_to(bit_output_stream)
            return
        base = self._base_value()
        digits = self._number_of_digits()
        base_val = 1
        next_pow = base
        for index in range(1, digits):
            base_val += next_pow
            if index + 1 < digits:
                next_pow *= base
        remaining = self._value - base_val
        digit_values = [0] * digits
        for index in range(digits):
            digit_values[index] = remaining % base
            remaining //= base
        for digit in reversed(digit_values):
            code = digit
            if code >= taboo:
                code += 1
            write_unsigned_long(bit_output_stream, code, n)
        self._taboo_pattern.write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TabooInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"TabooInteger({self._value}, {self._taboo_pattern!r})"


__all__ = ["TabooInteger"]
