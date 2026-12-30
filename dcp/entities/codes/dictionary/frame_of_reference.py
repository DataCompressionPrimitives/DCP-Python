"""Frame-of-reference encoding with minimum-width bit packing."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.constants import BITS_IN_A_BYTE, BITS_IN_A_LONG, BITS_IN_AN_INT
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import to_signed_64

_MAXIMUM_LONG_RESIDUAL_BITS = BITS_IN_A_LONG - 1
_INT_MIN = -(1 << 31)
_INT_MAX = (1 << 31) - 1
_LONG_MIN = -(1 << 63)
_LONG_MAX = (1 << 63) - 1
_MASK_32 = 0xFFFFFFFF


def _signed_int32(value: int) -> int:
    masked = value & _MASK_32
    return masked - (1 << 32) if masked >= (1 << 31) else masked


class FrameOfReference:
    """Encode integer sequences relative to each block's minimum value."""

    @staticmethod
    def write_ints(output: BitOutputStream | None, values: Sequence[int] | None, block_size: int) -> None:
        if output is None or values is None:
            raise InvalidArgumentError("Output and values must not be null.")
        for value in values:
            if value < _INT_MIN or value > _INT_MAX:
                raise InvalidArgumentError(f"Integer value out of 32-bit range: {value}")
        count = len(values)
        BitStreamCodecSupport.write_unsigned(output, count, BITS_IN_AN_INT)
        BitStreamCodecSupport.write_unsigned(output, max(0, block_size), BITS_IN_AN_INT)
        if count == 0:
            return
        actual_block_size = len(values) if block_size <= 0 else block_size
        for start in range(0, count, actual_block_size):
            length = min(actual_block_size, count - start)
            reference = values[start]
            maximum = reference
            for index in range(1, length):
                value = values[start + index]
                if value < reference:
                    reference = value
                if value > maximum:
                    maximum = value
            maximum_residual = maximum - reference
            width = 0 if maximum_residual == 0 else maximum_residual.bit_length()
            BitStreamCodecSupport.write_fixed_width(output, reference & _MASK_32, BITS_IN_AN_INT)
            BitStreamCodecSupport.write_unsigned(output, width, BITS_IN_A_BYTE)
            for index in range(length):
                residual = values[start + index] - reference
                BitStreamCodecSupport.write_fixed_width(output, residual, width)

    @staticmethod
    def read_ints(input: BitInputStream | None) -> list[int]:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        count = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        block_size = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        if count < 0 or block_size < 0:
            raise InvalidArgumentError("Invalid frame-of-reference header.")
        values = [0] * count
        if count == 0:
            return values
        actual_block_size = count if block_size == 0 else block_size
        for start in range(0, count, actual_block_size):
            length = min(actual_block_size, count - start)
            reference = _signed_int32(BitStreamCodecSupport.read_fixed_width(input, BITS_IN_AN_INT))
            width = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
            if width > BITS_IN_AN_INT:
                raise InvalidArgumentError(f"Invalid FOR bit width: {width}")
            for index in range(length):
                residual = BitStreamCodecSupport.read_fixed_width(input, width)
                values[start + index] = _signed_int32(reference + residual)
        return values

    @staticmethod
    def write_longs(output: BitOutputStream | None, values: Sequence[int] | None, block_size: int) -> None:
        if output is None or values is None:
            raise InvalidArgumentError("Output and values must not be null.")
        for value in values:
            if value < _LONG_MIN or value > _LONG_MAX:
                raise InvalidArgumentError(f"Long value out of 64-bit range: {value}")
        count = len(values)
        BitStreamCodecSupport.write_unsigned(output, count, BITS_IN_AN_INT)
        BitStreamCodecSupport.write_unsigned(output, max(0, block_size), BITS_IN_AN_INT)
        if count == 0:
            return
        actual_block_size = len(values) if block_size <= 0 else block_size
        for start in range(0, count, actual_block_size):
            length = min(actual_block_size, count - start)
            reference = values[start]
            maximum = reference
            for index in range(1, length):
                value = values[start + index]
                if value < reference:
                    reference = value
                if value > maximum:
                    maximum = value
            maximum_residual = maximum - reference
            if maximum_residual > _LONG_MAX:
                raise InvalidArgumentError(f"FOR residual exceeds {_MAXIMUM_LONG_RESIDUAL_BITS} bits.")
            width = 0 if maximum_residual == 0 else maximum_residual.bit_length()
            if width > _MAXIMUM_LONG_RESIDUAL_BITS:
                raise InvalidArgumentError(f"FOR residual exceeds {_MAXIMUM_LONG_RESIDUAL_BITS} bits.")
            BitStreamCodecSupport.write_fixed_width(output, reference, BITS_IN_A_LONG)
            BitStreamCodecSupport.write_unsigned(output, width, BITS_IN_A_BYTE)
            for index in range(length):
                residual = values[start + index] - reference
                if residual < _LONG_MIN or residual > _LONG_MAX:
                    raise InvalidArgumentError(f"FOR residual exceeds {_MAXIMUM_LONG_RESIDUAL_BITS} bits.")
                BitStreamCodecSupport.write_fixed_width(output, residual, width)

    @staticmethod
    def read_longs(input: BitInputStream | None) -> list[int]:
        if input is None:
            raise InvalidArgumentError("Input must not be null.")
        count = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        block_size = _signed_int32(BitStreamCodecSupport.read_unsigned(input, BITS_IN_AN_INT))
        if count < 0 or block_size < 0:
            raise InvalidArgumentError("Invalid frame-of-reference header.")
        values = [0] * count
        if count == 0:
            return values
        actual_block_size = count if block_size == 0 else block_size
        for start in range(0, count, actual_block_size):
            length = min(actual_block_size, count - start)
            reference = BitStreamCodecSupport.read_fixed_width(input, BITS_IN_A_LONG)
            width = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
            if width > _MAXIMUM_LONG_RESIDUAL_BITS:
                raise InvalidArgumentError(f"Invalid FOR bit width: {width}")
            for index in range(length):
                residual = BitStreamCodecSupport.read_fixed_width(input, width)
                values[start + index] = to_signed_64(reference + residual)
        return values
