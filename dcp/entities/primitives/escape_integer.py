"""Escape-coded non-negative integer primitive."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.bit import BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _resolve_block_bits(block_bits: Sequence[int] | int | None, extra_block_bits: tuple[int, ...]) -> tuple[int, ...]:
    if block_bits is None:
        resolved: tuple[int, ...] = ()
    elif isinstance(block_bits, int):
        resolved = (block_bits,) + extra_block_bits
    else:
        resolved = tuple(block_bits) + extra_block_bits
    if not resolved:
        raise InvalidArgumentError("At least one block width is required.")
    for bits in resolved:
        if bits < 1 or bits > 63:
            raise InvalidArgumentError(f"Block width must be in range 1-63. Width: {bits}")
    return resolved


def _maximum_value(bits: int) -> int:
    return (1 << bits) - 1


class EscapeInteger(BitStreamSerializable):
    """Escape-coded non-negative integer using fixed-width blocks."""

    __slots__ = ("_block_bits", "_value")

    def __init__(
        self,
        value: int = 0,
        block_bits: Sequence[int] | int | None = None,
        *extra_block_bits: int,
    ) -> None:
        _validate_value(value)
        resolved = _resolve_block_bits(block_bits, extra_block_bits)
        self._value = value
        self._block_bits = resolved

    @property
    def value(self) -> int:
        return self._value

    @property
    def block_bits(self) -> tuple[int, ...]:
        return self._block_bits

    @property
    def size_in_bits(self) -> int:
        return self.size_in_bits_for_value(self._value, self._block_bits)

    @staticmethod
    def size_in_bits_for_value(
        value: int,
        block_bits: Sequence[int] | int | None = None,
        *extra_block_bits: int,
    ) -> int:
        _validate_value(value)
        resolved = _resolve_block_bits(block_bits, extra_block_bits)
        remaining = value
        total_bits = 0
        for block_index, bits in enumerate(resolved):
            max_value = _maximum_value(bits)
            last_block = block_index == len(resolved) - 1
            max_data = max_value if last_block else max_value - 1
            total_bits += bits
            if remaining <= max_data:
                return total_bits
            if last_block:
                raise InvalidArgumentError("Value too large for configured Escape blocks.")
            remaining -= max_value
        raise InvalidArgumentError("Value too large for configured Escape blocks.")

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        block_bits: Sequence[int] | int | None = None,
        *extra_block_bits: int,
    ) -> EscapeInteger:
        resolved = _resolve_block_bits(block_bits, extra_block_bits)
        minimum_value = 0
        for block_index, bits in enumerate(resolved):
            max_value = _maximum_value(bits)
            last_block = block_index == len(resolved) - 1
            chunk = read_unsigned_long(bit_input_stream, bits)
            if not last_block and chunk == max_value:
                if max_value > _LONG_MAX - minimum_value:
                    raise InvalidArgumentError("Escape decoded value out of range.")
                minimum_value += max_value
                continue
            if chunk > _LONG_MAX - minimum_value:
                raise InvalidArgumentError("Escape decoded value out of range.")
            decoded_value = minimum_value + chunk
            return cls(decoded_value, resolved)
        raise InvalidArgumentError("Escape code did not terminate within configured blocks.")

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        remaining = self._value
        for block_index, bits in enumerate(self._block_bits):
            max_value = _maximum_value(bits)
            last_block = block_index == len(self._block_bits) - 1
            max_data = max_value if last_block else max_value - 1
            if remaining <= max_data:
                write_unsigned_long(bit_output_stream, remaining, bits)
                return
            write_unsigned_long(bit_output_stream, max_value, bits)
            remaining -= max_value
        raise InvalidArgumentError("Value too large for configured Escape blocks.")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EscapeInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"EscapeInteger({self._value}, {self._block_bits})"


__all__ = ["EscapeInteger"]
