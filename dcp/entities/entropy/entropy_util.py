"""Bit-width and digit-count utilities shared by integer and entropy primitives."""

from __future__ import annotations

from dcp.entities.constants import BITS_IN_A_INTEGER
from dcp.errors import InvalidArgumentError
from dcp.util import to_unsigned_64


class EntropyUtil:
    """Static helpers for digit counts and representable bit ranges."""

    @staticmethod
    def find_size_of_digits_to_hold(given_value: int, base: int) -> int:
        if base <= 1:
            raise InvalidArgumentError("Base must be greater than 1.")
        if given_value == 0:
            return 1
        digits = 0
        value = given_value
        while value > 0:
            value //= base
            digits += 1
        return digits

    @staticmethod
    def find_size_of_bits_to_hold_with_complement(given_value: int) -> int:
        bit_count = 0
        bit_shift_value = to_unsigned_64(given_value)
        while bit_shift_value != 0:
            bit_shift_value >>= 1
            bit_count += 1
        return bit_count

    @staticmethod
    def find_size_of_bits_to_hold(given_value: int) -> int:
        is_negative = given_value < 0
        magnitude = -given_value if is_negative else given_value
        bit_count = EntropyUtil.find_size_of_bits_to_hold_with_complement(magnitude)
        return bit_count + (1 if is_negative else 0)

    @staticmethod
    def find_size_of_bits_to_hold_big(given_value: int) -> int:
        is_negative = given_value < 0
        bit_count = abs(given_value).bit_length()
        return bit_count + (1 if is_negative else 0)

    @staticmethod
    def find_maximum_value_representible(size_in_bits: int) -> int:
        min_size_in_bits = 0
        max_size_in_bits = BITS_IN_A_INTEGER - 1
        if size_in_bits < min_size_in_bits:
            raise InvalidArgumentError(f"Size lesser than Minimum. Size: {size_in_bits} Minimum: {min_size_in_bits}")
        if size_in_bits > max_size_in_bits:
            raise InvalidArgumentError(f"Size greater than Maximum. Size: {size_in_bits} Maximum: {max_size_in_bits}")
        return (1 << size_in_bits) - 1

    @staticmethod
    def find_maximum_value_representible_big(size_in_bits: int) -> int:
        min_size_in_bits = 0
        if size_in_bits < min_size_in_bits:
            raise InvalidArgumentError(f"Size lesser than Minimum. Size: {size_in_bits} Minimum: {min_size_in_bits}")
        return (1 << size_in_bits) - 1


__all__ = ["EntropyUtil"]
