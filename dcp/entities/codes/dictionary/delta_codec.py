"""Delta transform and bit-stream serializer for signed 64-bit integers."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.constants import BITS_IN_AN_INT
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_LONG_MIN = -(1 << 63)
_LONG_MAX = (1 << 63) - 1
_INT_MAX = (1 << 31) - 1


class DeltaCodec:
    """Delta encode and decode sequences of signed 64-bit integers."""

    @staticmethod
    def encode(values: Sequence[int] | None) -> list[int]:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        deltas: list[int] = []
        previous_value = 0
        for value in values:
            delta = value - previous_value
            if delta < _LONG_MIN or delta > _LONG_MAX:
                raise InvalidArgumentError("Delta value out of range.")
            deltas.append(delta)
            previous_value = value
        return deltas

    @staticmethod
    def decode(deltas: Sequence[int] | None) -> list[int]:
        if deltas is None:
            raise InvalidArgumentError("Deltas must not be null.")
        values: list[int] = []
        current_value = 0
        for delta in deltas:
            current_value = current_value + delta
            if current_value < _LONG_MIN or current_value > _LONG_MAX:
                raise InvalidArgumentError("Delta decoded value out of range.")
            values.append(current_value)
        return values

    @staticmethod
    def write_to(bit_output_stream: BitOutputStream | None, values: Sequence[int] | None, delta_bits: int) -> None:
        if bit_output_stream is None:
            raise InvalidArgumentError("BitOutputStream must not be null.")
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if delta_bits < 1 or delta_bits > 64:
            raise InvalidArgumentError(f"Delta width must be in range 1-64. Width: {delta_bits}")
        deltas = DeltaCodec.encode(values)
        BitStreamCodecSupport.write_unsigned(bit_output_stream, len(values), BITS_IN_AN_INT)
        for delta in deltas:
            BitStreamCodecSupport.write_signed(bit_output_stream, delta, delta_bits)

    @staticmethod
    def read_from(bit_input_stream: BitInputStream | None, delta_bits: int) -> list[int]:
        if bit_input_stream is None:
            raise InvalidArgumentError("BitInputStream must not be null.")
        if delta_bits < 1 or delta_bits > 64:
            raise InvalidArgumentError(f"Delta width must be in range 1-64. Width: {delta_bits}")
        count = BitStreamCodecSupport.read_unsigned(bit_input_stream, BITS_IN_AN_INT)
        if count > _INT_MAX:
            raise InvalidArgumentError(f"Delta count out of range. Count: {count}")
        deltas = [BitStreamCodecSupport.read_signed(bit_input_stream, delta_bits) for _ in range(count)]
        return DeltaCodec.decode(deltas)
