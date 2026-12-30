"""Configurable cyclic redundancy checks with Java-compatible semantics."""

from __future__ import annotations

from typing import Optional

from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BytesLike


def _reverse_bits(value: int, bits: int) -> int:
    result = 0
    for index in range(bits):
        result = (result << 1) | ((value >> index) & 1)
    return result


class Crc:
    """Immutable configurable CRC engine for widths 1 through 32 bits."""

    MAXIMUM_WIDTH = 32

    def __init__(
        self,
        width: int,
        polynomial: int,
        initial_value: int,
        reflect_input: bool,
        reflect_output: bool,
        xor_out: int,
    ) -> None:
        if width < 1 or width > self.MAXIMUM_WIDTH:
            raise InvalidArgumentError(f"CRC width must be in range 1-32: {width}")
        mask = 0xFFFFFFFF if width == self.MAXIMUM_WIDTH else (1 << width) - 1
        if polynomial < 0:
            raise InvalidArgumentError(f"CRC polynomial must be non-negative: {polynomial}")
        high_bits = polynomial & ~mask
        implicit_top_bit = 1 << width
        if high_bits != 0 and high_bits != implicit_top_bit:
            raise InvalidArgumentError(f"CRC polynomial exceeds width {width} (full top bit allowed): 0x{polynomial:x}")
        normalized_polynomial = polynomial & mask
        if normalized_polynomial == 0:
            raise InvalidArgumentError("CRC polynomial must not be zero.")
        self._validate_value(width, mask, initial_value, "Initial value")
        self._validate_value(width, mask, xor_out, "XOR out")
        self._width = width
        self._polynomial = normalized_polynomial
        self._initial_value = initial_value
        self._reflect_input = reflect_input
        self._reflect_output = reflect_output
        self._xor_out = xor_out
        self._mask = mask

    @classmethod
    def of(
        cls,
        width: int,
        polynomial: int,
        initial_value: int,
        reflect_input: bool,
        reflect_output: bool,
        xor_out: int,
    ) -> Crc:
        return cls(width, polynomial, initial_value, reflect_input, reflect_output, xor_out)

    @classmethod
    def crc32(cls) -> Crc:
        """Standard CRC-32/ISO-HDLC (IEEE) used by PNG and many containers."""

        return cls(32, 0x04C11DB7, 0xFFFFFFFF, True, True, 0xFFFFFFFF)

    @classmethod
    def ft8(cls) -> Crc:
        """FT8/FT4 CRC-14 with polynomial ``0x6757`` and normalized low 14 bits."""

        return cls(14, 0x6757, 0, False, False, 0)

    @property
    def width(self) -> int:
        return self._width

    @property
    def polynomial(self) -> int:
        return self._polynomial

    @property
    def initial_value(self) -> int:
        return self._initial_value

    @property
    def reflect_input(self) -> bool:
        return self._reflect_input

    @property
    def reflect_output(self) -> bool:
        return self._reflect_output

    @property
    def xor_out(self) -> int:
        return self._xor_out

    def compute(
        self,
        data: BytesLike | None,
        offset: int = 0,
        length: Optional[int] = None,
    ) -> int:
        """Compute the CRC over ``data`` or a slice of it."""

        if data is None:
            raise InvalidArgumentError("Data must not be null.")
        buffer = memoryview(data).cast("B")
        if length is None:
            if offset < 0 or offset > len(buffer):
                raise IndexOutOfBoundsError(
                    f"Invalid CRC range. Offset: {offset} Length: {len(buffer)} Size: {len(buffer)}"
                )
            length = len(buffer) - offset
        if offset < 0 or length < 0 or offset > len(buffer) - length:
            raise IndexOutOfBoundsError(f"Invalid CRC range. Offset: {offset} Length: {length} Size: {len(buffer)}")
        crc = self._initial_value
        for index in range(length):
            current = int(buffer[offset + index])
            if self._reflect_input:
                current = _reverse_bits(current, 8)
            for bit in range(7, -1, -1):
                input_bit = (current >> bit) & 1
                top_bit = (crc >> (self._width - 1)) & 1
                crc = (crc << 1) & self._mask
                if (top_bit ^ input_bit) != 0:
                    crc ^= self._polynomial
        if self._reflect_output:
            crc = _reverse_bits(crc, self._width)
        return (crc ^ self._xor_out) & self._mask

    def compute_bits(self, data: BytesLike | None, bit_length: int) -> int:
        """Compute the CRC over the first ``bit_length`` bits in MSB-first order."""

        if data is None:
            raise InvalidArgumentError("Data must not be null.")
        buffer = memoryview(data).cast("B")
        if bit_length < 0 or bit_length > len(buffer) * 8:
            raise InvalidArgumentError(f"Invalid CRC bit length. Bits: {bit_length} Bytes: {len(buffer)}")
        crc = self._initial_value
        for bit_index in range(bit_length):
            byte_index = bit_index // 8
            bit_in_byte = 7 - (bit_index % 8)
            input_bit = (int(buffer[byte_index]) >> bit_in_byte) & 1
            top_bit = (crc >> (self._width - 1)) & 1
            crc = (crc << 1) & self._mask
            if (top_bit ^ input_bit) != 0:
                crc ^= self._polynomial
        return (crc ^ self._xor_out) & self._mask

    @staticmethod
    def _validate_value(width: int, mask: int, value: int, name: str) -> None:
        if value < 0 or (value & ~mask) != 0:
            raise InvalidArgumentError(f"{name} does not fit in {width} bits: {value}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Crc):
            return NotImplemented
        return (
            self._width == other._width
            and self._polynomial == other._polynomial
            and self._initial_value == other._initial_value
            and self._reflect_input == other._reflect_input
            and self._reflect_output == other._reflect_output
            and self._xor_out == other._xor_out
        )

    def __repr__(self) -> str:
        return (
            f"Crc(width={self._width}, polynomial=0x{self._polynomial:x}, "
            f"initial_value=0x{self._initial_value:x}, reflect_input={self._reflect_input}, "
            f"reflect_output={self._reflect_output}, xor_out=0x{self._xor_out:x})"
        )
