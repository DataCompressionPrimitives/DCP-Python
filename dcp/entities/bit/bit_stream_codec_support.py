"""Stream helpers built on ``BitStreamSerializable`` primitives."""

from __future__ import annotations

from typing import MutableSequence, Sequence, overload

from dcp.entities.constants import (
    BITS_IN_A_BYTE,
    BITS_IN_A_LONG,
    BITS_IN_AN_INT,
    BYTES_IN_A_LONG,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream, BytesLike
from dcp.util import read_unsigned_long, to_signed_64, to_unsigned_64, write_unsigned_long


class BitStreamCodecSupport:
    """Static helpers for framed, fixed-width and multi-value bit fields."""

    @staticmethod
    def write_unsigned(bit_output_stream: BitOutputStream, value: int, size_in_bits: int) -> None:
        if size_in_bits <= BITS_IN_A_LONG - 1:
            from dcp.entities.primitives.unsigned_integer import UnsignedInteger

            UnsignedInteger(value, size_in_bits).write_to(bit_output_stream)
        elif size_in_bits == BITS_IN_A_LONG:
            write_unsigned_long(bit_output_stream, value, size_in_bits)
        else:
            from dcp.entities.primitives.big_unsigned_integer import BigUnsignedInteger

            BigUnsignedInteger(value, size_in_bits).write_to(bit_output_stream)

    @staticmethod
    def read_unsigned(bit_input_stream: BitInputStream, size_in_bits: int) -> int:
        if size_in_bits <= BITS_IN_A_LONG - 1:
            from dcp.entities.primitives.unsigned_integer import UnsignedInteger

            return UnsignedInteger.read_from(bit_input_stream, size_in_bits).value
        if size_in_bits == BITS_IN_A_LONG:
            return read_unsigned_long(bit_input_stream, size_in_bits)
        from dcp.entities.primitives.big_unsigned_integer import BigUnsignedInteger

        return to_signed_64(BigUnsignedInteger.read_from(bit_input_stream, size_in_bits).value)

    @staticmethod
    @overload
    def write_fixed_width(bit_output_stream: BitOutputStream, value_or_values: int, width: int) -> None: ...

    @staticmethod
    @overload
    def write_fixed_width(
        bit_output_stream: BitOutputStream,
        value_or_values: Sequence[int],
        width: int,
        offset: int = 0,
        count: int | None = None,
    ) -> None: ...

    @staticmethod
    def write_fixed_width(
        bit_output_stream: BitOutputStream,
        value_or_values: int | Sequence[int],
        width: int,
        offset: int = 0,
        count: int | None = None,
    ) -> None:
        if isinstance(value_or_values, int):
            if bit_output_stream is None:
                raise InvalidArgumentError("BitOutputStream must not be null.")
            BitStreamCodecSupport._validate_fixed_width(width)
            write_unsigned_long(bit_output_stream, value_or_values, width)
            return
        if bit_output_stream is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        if value_or_values is None:
            raise InvalidArgumentError("Values must not be null.")
        BitStreamCodecSupport._validate_fixed_width(width)
        values = value_or_values
        length = len(values)
        actual_count = length - offset if count is None else count
        BitStreamCodecSupport._validate_range(length, offset, actual_count)
        for index in range(actual_count):
            write_unsigned_long(bit_output_stream, values[offset + index], width)

    @staticmethod
    @overload
    def read_fixed_width(bit_input_stream: BitInputStream, width: int, /) -> int: ...

    @staticmethod
    @overload
    def read_fixed_width(bit_input_stream: BitInputStream, count: int, width: int, /) -> list[int]: ...

    @staticmethod
    @overload
    def read_fixed_width(
        bit_input_stream: BitInputStream,
        values: MutableSequence[int],
        width: int,
        offset: int = 0,
        count: int | None = None,
        /,
    ) -> None: ...

    @staticmethod
    def read_fixed_width(
        bit_input_stream: BitInputStream,
        count_or_values: int | MutableSequence[int],
        width: int | None = None,
        offset: int = 0,
        count: int | None = None,
    ) -> int | list[int] | None:
        if width is None:
            if not isinstance(count_or_values, int):
                raise InvalidArgumentError("Width must be an integer.")
            if bit_input_stream is None:
                raise InvalidArgumentError("BitInputStream must not be null.")
            BitStreamCodecSupport._validate_fixed_width(count_or_values)
            return read_unsigned_long(bit_input_stream, count_or_values)
        if isinstance(count_or_values, int):
            value_count = count_or_values
            if value_count < 0:
                raise InvalidArgumentError(f"Negative value count: {value_count}")
            if bit_input_stream is None:
                raise InvalidArgumentError("BitInputStream must not be null.")
            BitStreamCodecSupport._validate_fixed_width(width)
            return [read_unsigned_long(bit_input_stream, width) for _ in range(value_count)]
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        if count_or_values is None:
            raise InvalidArgumentError("Values must not be null.")
        BitStreamCodecSupport._validate_fixed_width(width)
        values = count_or_values
        actual_count = len(values) - offset if count is None else count
        BitStreamCodecSupport._validate_range(len(values), offset, actual_count)
        for index in range(actual_count):
            values[offset + index] = read_unsigned_long(bit_input_stream, width)
        return None

    @staticmethod
    def write_signed(bit_output_stream: BitOutputStream, value: int, size_in_bits: int) -> None:
        if bit_output_stream is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        from dcp.entities.primitives.integer import Integer

        Integer(value, size_in_bits).write_to(bit_output_stream)

    @staticmethod
    def read_signed(bit_input_stream: BitInputStream, size_in_bits: int) -> int:
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        from dcp.entities.primitives.integer import Integer

        return Integer.read_from(bit_input_stream, size_in_bits).value

    @staticmethod
    def checked_int_length(hint: int | None, codec_name: str) -> int:
        if hint is None or hint < 0:
            raise InvalidArgumentError(f"{codec_name} length hint must be non-negative.")
        if hint > (1 << 31) - 1:
            raise InvalidArgumentError(f"{codec_name} length hint exceeds {(1 << 31) - 1}. Value: {hint}")
        return int(hint)

    @staticmethod
    def read_bytes(bit_input_stream: BitInputStream, count: int) -> bytes:
        if count < 0:
            raise InvalidArgumentError(f"Negative byte count: {count}")
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        return bit_input_stream.read_bytes(count)

    @staticmethod
    def write_int(bit_output_stream: BitOutputStream, value: int) -> None:
        BitStreamCodecSupport.write_signed(bit_output_stream, value, BITS_IN_AN_INT)

    @staticmethod
    def read_int(bit_input_stream: BitInputStream) -> int:
        return BitStreamCodecSupport.read_signed(bit_input_stream, BITS_IN_AN_INT)

    @staticmethod
    def write_double(bit_output_stream: BitOutputStream, value: float) -> None:
        if bit_output_stream is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        from dcp.entities.primitives.decimal import Decimal

        Decimal(value).write_to(bit_output_stream)

    @staticmethod
    def read_double(bit_input_stream: BitInputStream) -> float:
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        from dcp.entities.primitives.decimal import Decimal

        return Decimal.read_from(bit_input_stream).double_value()

    @staticmethod
    def write_doubles(bit_output_stream: BitOutputStream, values: Sequence[float]) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        BitStreamCodecSupport.write_int(bit_output_stream, len(values))
        for value in values:
            BitStreamCodecSupport.write_double(bit_output_stream, value)

    @staticmethod
    def read_doubles(bit_input_stream: BitInputStream) -> list[float]:
        count = BitStreamCodecSupport.read_int(bit_input_stream)
        if count < 0:
            raise InvalidArgumentError(f"Negative value count: {count}")
        return [BitStreamCodecSupport.read_double(bit_input_stream) for _ in range(count)]

    @staticmethod
    def write_bytes(bit_output_stream: BitOutputStream, data: BytesLike) -> None:
        if bit_output_stream is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        if data is None:
            raise InvalidArgumentError("Bytes must not be null.")
        bit_output_stream.write_bytes(data)

    @staticmethod
    def write_little_endian(bit_output_stream: BitOutputStream, value: int, byte_count: int) -> None:
        if bit_output_stream is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        BitStreamCodecSupport._validate_byte_count(byte_count)
        unsigned = to_unsigned_64(value)
        for byte_iter in range(byte_count):
            bit_output_stream.write_byte((unsigned >> (BITS_IN_A_BYTE * byte_iter)) & 0xFF)

    @staticmethod
    def read_little_endian(bit_input_stream: BitInputStream, byte_count: int) -> int:
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        BitStreamCodecSupport._validate_byte_count(byte_count)
        value = 0
        for byte_iter in range(byte_count):
            value |= (bit_input_stream.read_byte() & 0xFF) << (BITS_IN_A_BYTE * byte_iter)
        return to_signed_64(value)

    @staticmethod
    def _validate_byte_count(byte_count: int) -> None:
        if byte_count < 0 or byte_count > BYTES_IN_A_LONG:
            raise InvalidArgumentError(f"Byte count must be in range 0-{BYTES_IN_A_LONG}. Byte count: {byte_count}")

    @staticmethod
    def _validate_fixed_width(width: int) -> None:
        if width < 0 or width > BITS_IN_A_LONG:
            raise InvalidArgumentError(f"Fixed width must be in range 0-{BITS_IN_A_LONG}. Width: {width}")

    @staticmethod
    def _validate_range(length: int, offset: int, count: int) -> None:
        if offset < 0 or count < 0 or offset > length - count:
            raise InvalidArgumentError(f"Invalid range. Offset: {offset}, count: {count}, length: {length}")


__all__ = ["BitStreamCodecSupport"]
