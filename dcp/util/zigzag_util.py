"""ZigZag integer mappings and JPEG-style square scan-order permutation."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError


def _validate_width(bit_width: int) -> None:
    if bit_width not in (32, 64):
        raise InvalidArgumentError(f"Bit width must be 32 or 64. Width: {bit_width}")


def zigzag_encode(value: int, bit_width: int = 64) -> int:
    """Map a signed integer to an unsigned ZigZag value of ``bit_width`` bits."""

    _validate_width(bit_width)
    mask = (1 << bit_width) - 1
    value &= mask
    signed = value - (1 << bit_width) if value >> (bit_width - 1) else value
    return ((signed << 1) ^ (signed >> (bit_width - 1))) & mask


def zigzag_decode(encoded_value: int, bit_width: int = 64) -> int:
    """Invert :func:`zigzag_encode` and return a signed integer."""

    _validate_width(bit_width)
    mask = (1 << bit_width) - 1
    encoded = encoded_value & mask
    decoded = (encoded >> 1) ^ -(encoded & 1)
    return decoded


def zigzag_order(size: int) -> list[int]:
    """Return row-major indices of a square matrix in diagonal zigzag order."""

    if size < 1:
        raise InvalidArgumentError(f"Matrix size must be positive: {size}")
    order: list[int] = []
    for diagonal in range(2 * (size - 1) + 1):
        low = max(0, diagonal - (size - 1))
        high = min(diagonal, size - 1)
        x_values = range(low, high + 1) if diagonal % 2 == 0 else range(high, low - 1, -1)
        for x in x_values:
            y = diagonal - x
            order.append(y * size + x)
    return order
