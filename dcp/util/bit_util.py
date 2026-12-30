"""Fixed-width bit helpers with Java-compatible 64-bit two's-complement semantics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dcp.entities.constants import BITS_IN_A_LONG, MASK_64
from dcp.errors import InvalidArgumentError

if TYPE_CHECKING:
    from dcp.io import BitInputStream, BitOutputStream


def to_unsigned_64(value: int) -> int:
    """Return the low 64 bits of ``value`` as an unsigned integer."""

    return value & MASK_64


def to_signed_64(value: int) -> int:
    """Interpret the low 64 bits of ``value`` as a signed Java-style long."""

    value &= MASK_64
    return value - (1 << 64) if value >= (1 << 63) else value


def write_unsigned_long(output: BitOutputStream, value: int, size_in_bits: int) -> None:
    """Write ``value`` as a big-endian fixed-width bit field.

    Widths above 64 write leading zero bits, matching DCP-Java's
    ``BitUtil.writeUnsignedLong``.
    """

    from dcp.entities.bit import Bit

    if size_in_bits < 0:
        raise InvalidArgumentError(f"Size cannot be negative. Size: {size_in_bits}")
    for _ in range(max(0, size_in_bits - BITS_IN_A_LONG)):
        output.write_bit(Bit.FALSE)
    bits_to_write = min(size_in_bits, BITS_IN_A_LONG)
    unsigned = to_unsigned_64(value)
    for bit_index in range(bits_to_write - 1, -1, -1):
        output.write_bit(Bit.TRUE if (unsigned >> bit_index) & 1 else Bit.FALSE)


def read_unsigned_long(input_stream: BitInputStream, size_in_bits: int) -> int:
    """Read a big-endian fixed-width field and return it as a signed 64-bit value."""

    if size_in_bits < 0:
        raise InvalidArgumentError(f"Size cannot be negative. Size: {size_in_bits}")
    for _ in range(max(0, size_in_bits - BITS_IN_A_LONG)):
        if input_stream.read_bit():
            raise InvalidArgumentError(f"Value does not fit in 64 bits. Width: {size_in_bits}")
    bits_to_read = min(size_in_bits, BITS_IN_A_LONG)
    value = 0
    for _ in range(bits_to_read):
        value = (value << 1) | int(input_stream.read_bit())
    return to_signed_64(value)
