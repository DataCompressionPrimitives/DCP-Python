"""One-dimensional lifting wavelet transforms for even-length signals."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.constants import MASK_32
from dcp.errors import InvalidArgumentError

CDF97_ALPHA = -1.586134342059924
CDF97_BETA = -0.052980118572961
CDF97_GAMMA = 0.882911075530934
CDF97_DELTA = 0.443506852043971
CDF97_K = 1.230174104914001


def _to_int32(value: int) -> int:
    value &= MASK_32
    return value - (1 << 32) if value >= (1 << 31) else value


def _validate_even(samples: Sequence[float] | Sequence[int]) -> int:
    if samples is None:
        raise InvalidArgumentError("Input must not be null.")
    if len(samples) & 1:
        raise InvalidArgumentError(f"Wavelet transform length must be even: {len(samples)}")
    return len(samples) // 2


def _pack(even: list[float] | list[int], odd: list[float] | list[int]) -> list:
    return list(even) + list(odd)


def _unpack(even: list[float] | list[int], odd: list[float] | list[int]) -> list:
    result: list = [0] * (len(even) + len(odd))
    for index in range(len(even)):
        result[2 * index] = even[index]
        result[2 * index + 1] = odd[index]
    return result


def haar_forward(input_samples: Sequence[float]) -> list[float]:
    """Apply the reversible Haar lifting transform to an even-length signal."""

    half = _validate_even(input_samples)
    even = [0.0] * half
    odd = [0.0] * half
    for index in range(half):
        even[index] = input_samples[2 * index]
        odd[index] = input_samples[2 * index + 1] - even[index]
        even[index] += 0.5 * odd[index]
    return _pack(even, odd)


def haar_inverse(transformed: Sequence[float]) -> list[float]:
    """Invert :func:`haar_forward`."""

    half = _validate_even(transformed)
    even = [0.0] * half
    odd = [0.0] * half
    for index in range(half):
        even[index] = transformed[index] - 0.5 * transformed[half + index]
        odd[index] = transformed[half + index] + even[index]
    return _unpack(even, odd)


def lift53_forward(input_samples: Sequence[float]) -> list[float]:
    """Apply the LeGall 5/3 lifting transform to an even-length signal."""

    half = _validate_even(input_samples)
    even = [0.0] * half
    odd = [0.0] * half
    for index in range(half):
        even[index] = input_samples[2 * index]
        odd[index] = input_samples[2 * index + 1]
    for index in range(half):
        odd[index] -= 0.5 * (even[index] + even[(index + 1) % half])
    for index in range(half):
        even[index] += 0.25 * (odd[(index - 1 + half) % half] + odd[index])
    return _pack(even, odd)


def lift53_inverse(transformed: Sequence[float]) -> list[float]:
    """Invert :func:`lift53_forward`."""

    half = _validate_even(transformed)
    even = [0.0] * half
    odd = [0.0] * half
    for index in range(half):
        even[index] = transformed[index]
        odd[index] = transformed[half + index]
    for index in range(half):
        even[index] -= 0.25 * (odd[(index - 1 + half) % half] + odd[index])
    for index in range(half):
        odd[index] += 0.5 * (even[index] + even[(index + 1) % half])
    return _unpack(even, odd)


def lift97_forward(input_samples: Sequence[float]) -> list[float]:
    """Apply the CDF 9/7 lifting transform to an even-length signal."""

    half = _validate_even(input_samples)
    even = [0.0] * half
    odd = [0.0] * half
    for index in range(half):
        even[index] = input_samples[2 * index]
        odd[index] = input_samples[2 * index + 1]
    for index in range(half):
        odd[index] += CDF97_ALPHA * (even[index] + even[(index + 1) % half])
    for index in range(half):
        even[index] += CDF97_BETA * (odd[index] + odd[(index - 1 + half) % half])
    for index in range(half):
        odd[index] += CDF97_GAMMA * (even[index] + even[(index + 1) % half])
    for index in range(half):
        even[index] += CDF97_DELTA * (odd[index] + odd[(index - 1 + half) % half])
    for index in range(half):
        even[index] /= CDF97_K
        odd[index] *= CDF97_K
    return _pack(even, odd)


def lift97_inverse(transformed: Sequence[float]) -> list[float]:
    """Invert :func:`lift97_forward`."""

    half = _validate_even(transformed)
    even = [0.0] * half
    odd = [0.0] * half
    for index in range(half):
        even[index] = transformed[index] * CDF97_K
        odd[index] = transformed[half + index] / CDF97_K
    for index in range(half):
        even[index] -= CDF97_DELTA * (odd[index] + odd[(index - 1 + half) % half])
    for index in range(half):
        odd[index] -= CDF97_GAMMA * (even[index] + even[(index + 1) % half])
    for index in range(half):
        even[index] -= CDF97_BETA * (odd[index] + odd[(index - 1 + half) % half])
    for index in range(half):
        odd[index] -= CDF97_ALPHA * (even[index] + even[(index + 1) % half])
    return _unpack(even, odd)


def haar_forward_int(input_samples: Sequence[int]) -> list[int]:
    """Apply the integer Haar lifting transform with 32-bit wrapping arithmetic."""

    half = _validate_even(input_samples)
    even = [0] * half
    odd = [0] * half
    for index in range(half):
        even[index] = _to_int32(input_samples[2 * index])
        odd[index] = _to_int32(input_samples[2 * index + 1] - even[index])
        even[index] = _to_int32(even[index] + (odd[index] >> 1))
    return _pack(even, odd)


def haar_inverse_int(transformed: Sequence[int]) -> list[int]:
    """Invert :func:`haar_forward_int`."""

    half = _validate_even(transformed)
    even = [0] * half
    odd = [0] * half
    for index in range(half):
        even[index] = _to_int32(transformed[index])
        odd[index] = _to_int32(transformed[half + index])
    for index in range(half):
        even[index] = _to_int32(even[index] - (odd[index] >> 1))
    for index in range(half):
        odd[index] = _to_int32(odd[index] + even[index])
    return _unpack(even, odd)


def lift53_forward_int(input_samples: Sequence[int]) -> list[int]:
    """Apply the integer LeGall 5/3 lifting transform with 32-bit wrapping arithmetic."""

    half = _validate_even(input_samples)
    even = [0] * half
    odd = [0] * half
    for index in range(half):
        even[index] = _to_int32(input_samples[2 * index])
        odd[index] = _to_int32(input_samples[2 * index + 1])
    for index in range(half):
        total = _to_int32(even[index] + even[(index + 1) % half])
        odd[index] = _to_int32(odd[index] - (total >> 1))
    for index in range(half):
        total = _to_int32(_to_int32(odd[(index - 1 + half) % half] + odd[index]) + 2)
        even[index] = _to_int32(even[index] + (total >> 2))
    return _pack(even, odd)


def lift53_inverse_int(transformed: Sequence[int]) -> list[int]:
    """Invert :func:`lift53_forward_int`."""

    half = _validate_even(transformed)
    even = [0] * half
    odd = [0] * half
    for index in range(half):
        even[index] = _to_int32(transformed[index])
        odd[index] = _to_int32(transformed[half + index])
    for index in range(half):
        total = _to_int32(_to_int32(odd[(index - 1 + half) % half] + odd[index]) + 2)
        even[index] = _to_int32(even[index] - (total >> 2))
    for index in range(half):
        total = _to_int32(even[index] + even[(index + 1) % half])
        odd[index] = _to_int32(odd[index] + (total >> 1))
    return _unpack(even, odd)


__all__ = [
    "CDF97_ALPHA",
    "CDF97_BETA",
    "CDF97_DELTA",
    "CDF97_GAMMA",
    "CDF97_K",
    "haar_forward",
    "haar_forward_int",
    "haar_inverse",
    "haar_inverse_int",
    "lift53_forward",
    "lift53_forward_int",
    "lift53_inverse",
    "lift53_inverse_int",
    "lift97_forward",
    "lift97_inverse",
]
