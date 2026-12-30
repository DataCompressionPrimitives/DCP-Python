"""Even-Rodeh coded non-negative integer primitive."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _bit_length_of(value: int) -> int:
    return value.bit_length()


def _encode_chain(value: int) -> list[int]:
    chain: list[int] = []
    current_value = value
    while current_value > 3:
        chain.append(current_value)
        current_value = _bit_length_of(current_value)
    return chain


class EvenRodehInteger(BitStreamSerializable):
    """Even-Rodeh-coded non-negative integer."""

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
        if value <= 3:
            return 3
        chain = _encode_chain(value)
        total_bits = 4
        for chain_index in range(len(chain) - 1):
            total_bits += _bit_length_of(chain[chain_index])
        return total_bits

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> EvenRodehInteger:
        value = read_unsigned_long(bit_input_stream, 3)
        if value > 3:
            while True:
                continuation_bit = bit_input_stream.read_bit()
                if not bool(continuation_bit):
                    break
                if value > 63:
                    raise InvalidArgumentError("Even-Rodeh value out of range.")
                bits_to_read = int(value) - 1
                if bits_to_read > 62:
                    raise InvalidArgumentError("Even-Rodeh value out of range.")
                next_bits = read_unsigned_long(bit_input_stream, bits_to_read)
                value = (1 << bits_to_read) | next_bits
        return cls(value)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        if self._value <= 3:
            write_unsigned_long(bit_output_stream, self._value, 3)
            return
        chain = _encode_chain(self._value)
        inner_value = chain.pop()
        write_unsigned_long(bit_output_stream, inner_value, 3)
        for current_value in reversed(chain):
            bits_to_write = _bit_length_of(current_value) - 1
            bit_output_stream.write_bit(Bit.TRUE)
            write_unsigned_long(bit_output_stream, current_value, bits_to_write)
        bit_output_stream.write_bit(Bit.FALSE)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EvenRodehInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"EvenRodehInteger({self._value})"


__all__ = ["EvenRodehInteger"]
