"""Radix-2 Cooley-Tukey Fast Fourier Transform with precomputed twiddle factors."""

from __future__ import annotations

import math

from dcp.errors import InvalidArgumentError


def forward(real: list[float], imaginary: list[float]) -> None:
    """Transform ``real`` and ``imaginary`` in place using the negative exponent."""

    _transform(real, imaginary, inverse=False)


def inverse(real: list[float], imaginary: list[float]) -> None:
    """Transform ``real`` and ``imaginary`` in place using the positive exponent."""

    _transform(real, imaginary, inverse=True)


def _transform(real: list[float], imaginary: list[float], *, inverse: bool) -> None:
    if real is None or imaginary is None:
        raise InvalidArgumentError("Transform arrays must not be null.")
    if len(real) != len(imaginary):
        raise InvalidArgumentError("Real and imaginary arrays must have the same length.")
    length = len(real)
    if length == 0:
        return
    if length & (length - 1):
        raise InvalidArgumentError(f"FFT length must be a power of two: {length}")

    reversed_index = 0
    for index in range(length):
        if index < reversed_index:
            real[index], real[reversed_index] = real[reversed_index], real[index]
            imaginary[index], imaginary[reversed_index] = imaginary[reversed_index], imaginary[index]
        bit = length >> 1
        while bit > 0 and (reversed_index & bit):
            reversed_index ^= bit
            bit >>= 1
        reversed_index ^= bit

    half_length = length >> 1
    cosine = [0.0] * half_length
    sine = [0.0] * half_length
    direction = 2.0 if inverse else -2.0
    for index in range(half_length):
        angle = direction * math.pi * index / length
        cosine[index] = math.cos(angle)
        sine[index] = math.sin(angle)

    span = 2
    while span <= length:
        half = span >> 1
        twiddle_step = length // span
        for offset in range(0, length, span):
            for butterfly in range(half):
                even = offset + butterfly
                odd = even + half
                table_index = butterfly * twiddle_step
                twiddle_real = cosine[table_index]
                twiddle_imaginary = sine[table_index]
                odd_real = real[odd] * twiddle_real - imaginary[odd] * twiddle_imaginary
                odd_imaginary = real[odd] * twiddle_imaginary + imaginary[odd] * twiddle_real
                real[odd] = real[even] - odd_real
                imaginary[odd] = imaginary[even] - odd_imaginary
                real[even] += odd_real
                imaginary[even] += odd_imaginary
        span <<= 1

    if inverse:
        for index in range(length):
            real[index] /= length
            imaginary[index] /= length


__all__ = ["forward", "inverse"]
