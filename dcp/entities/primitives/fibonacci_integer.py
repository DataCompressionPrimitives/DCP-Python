"""Fibonacci (C1, order 2) coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import to_signed_64

_LONG_MAX = (1 << 63) - 1
_UNSIGNED_2_63 = 1 << 63
_MASK_64 = (1 << 64) - 1


def _build_fibonacci_numbers() -> tuple[int, ...]:
    numbers = [1, 2]
    while True:
        last_value = numbers[-1]
        previous_value = numbers[-2]
        if last_value > _LONG_MAX - previous_value:
            break
        numbers.append(last_value + previous_value)
    return tuple(numbers)


_FIBONACCI_NUMBERS = _build_fibonacci_numbers()


def _validate(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _shifted_unsigned_value(value: int) -> int:
    return _UNSIGNED_2_63 if value == _LONG_MAX else value + 1


def _highest_index(shifted_value: int) -> int:
    for index in range(len(_FIBONACCI_NUMBERS) - 1, -1, -1):
        if shifted_value >= _FIBONACCI_NUMBERS[index]:
            return index
    return -1


class FibonacciInteger(BitStreamSerializable):
    """Fibonacci-coded non-negative integer."""

    __slots__ = ("_value",)

    def __init__(self, value: int = 0) -> None:
        _validate(value)
        self._value = value

    @property
    def value(self) -> int:
        return self._value

    @property
    def size_in_bits(self) -> int:
        return self.size_in_bits_for_value(self._value)

    @staticmethod
    def size_in_bits_for_value(value: int) -> int:
        _validate(value)
        highest_index = _highest_index(_shifted_unsigned_value(value))
        return highest_index + 2

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> FibonacciInteger:
        shifted_value = 0
        previous_bit_set = False
        fibonacci_index = 0
        while True:
            if fibonacci_index > len(_FIBONACCI_NUMBERS) + 1:
                raise InvalidArgumentError("Fibonacci value out of range.")
            current_bit_set = bool(bit_input_stream.read_bit())
            if current_bit_set:
                if previous_bit_set:
                    break
                if fibonacci_index >= len(_FIBONACCI_NUMBERS):
                    raise InvalidArgumentError("Fibonacci value out of range.")
                shifted_value = (shifted_value + _FIBONACCI_NUMBERS[fibonacci_index]) & _MASK_64
                previous_bit_set = True
            else:
                previous_bit_set = False
            fibonacci_index += 1
        decoded_value = to_signed_64(shifted_value - 1)
        return cls(decoded_value)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        shifted_value = _shifted_unsigned_value(self._value)
        highest_index = _highest_index(shifted_value)
        digit_bits = [False] * (highest_index + 1)
        remaining = shifted_value
        for index in range(highest_index, -1, -1):
            if remaining >= _FIBONACCI_NUMBERS[index]:
                digit_bits[index] = True
                remaining -= _FIBONACCI_NUMBERS[index]
        for index in range(highest_index + 1):
            bit_output_stream.write_bit(Bit.TRUE if digit_bits[index] else Bit.FALSE)
        bit_output_stream.write_bit(Bit.TRUE)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FibonacciInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"FibonacciInteger({self._value})"


__all__ = ["FibonacciInteger"]
