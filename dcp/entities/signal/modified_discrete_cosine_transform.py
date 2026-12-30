"""Modified Discrete Cosine Transform (MDCT) and inverse MDCT for lapped audio blocks."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.entities.signal import fast_fourier_transform as fft
from dcp.errors import InvalidArgumentError


def forward_fast(frame: Sequence[float]) -> list[float]:
    """Return MDCT coefficients using the FFT path for power-of-two block sizes."""

    coefficients = _validate_frame(frame)
    if coefficients & (coefficients - 1):
        return forward(frame)
    transform_length = 4 * coefficients
    real = [0.0] * transform_length
    imaginary = [0.0] * transform_length
    real[: len(frame)] = frame
    fft.forward(real, imaginary)
    spectrum = [0.0] * coefficients
    for k in range(coefficients):
        bin_index = 2 * k + 1
        phase = math.pi * (coefficients + 1) * bin_index / (4.0 * coefficients)
        spectrum[k] = real[bin_index] * math.cos(phase) + imaginary[bin_index] * math.sin(phase)
    return spectrum


def inverse_fast(spectrum: Sequence[float]) -> list[float]:
    """Invert MDCT coefficients using the FFT path for power-of-two block sizes."""

    coefficients = _validate_spectrum(spectrum)
    if coefficients & (coefficients - 1):
        return inverse(spectrum)
    transform_length = 4 * coefficients
    real = [0.0] * transform_length
    imaginary = [0.0] * transform_length
    for k in range(coefficients):
        bin_index = 2 * k + 1
        phase = math.pi * (coefficients + 1) * bin_index / (4.0 * coefficients)
        scaled = 4.0 * spectrum[k]
        cosine = math.cos(phase)
        sine = math.sin(phase)
        real[bin_index] = scaled * cosine
        imaginary[bin_index] = scaled * sine
        real[transform_length - bin_index] = scaled * cosine
        imaginary[transform_length - bin_index] = -scaled * sine
    fft.inverse(real, imaginary)
    return real[: 2 * coefficients]


def forward(frame: Sequence[float]) -> list[float]:
    """Return direct MDCT coefficients for a frame of ``2N`` samples."""

    coefficients = _validate_frame(frame)
    spectrum = [0.0] * coefficients
    scale = math.pi / coefficients
    for k in range(coefficients):
        total = 0.0
        for n in range(len(frame)):
            total += frame[n] * math.cos(scale * (n + 0.5 + coefficients / 2.0) * (k + 0.5))
        spectrum[k] = total
    return spectrum


def inverse(spectrum: Sequence[float]) -> list[float]:
    """Return the inverse MDCT frame of ``2N`` samples."""

    coefficients = _validate_spectrum(spectrum)
    frame = [0.0] * (2 * coefficients)
    scale = math.pi / coefficients
    normalization = 2.0 / coefficients
    for n in range(len(frame)):
        total = 0.0
        for k in range(coefficients):
            total += spectrum[k] * math.cos(scale * (n + 0.5 + coefficients / 2.0) * (k + 0.5))
        frame[n] = normalization * total
    return frame


def sine_window(frame_length: int) -> list[float]:
    """Return a sine analysis/synthesis window of ``frame_length`` samples."""

    if frame_length <= 0:
        raise InvalidArgumentError("Window length must be positive.")
    return [math.sin((math.pi / frame_length) * (index + 0.5)) for index in range(frame_length)]


def _validate_frame(frame: Sequence[float]) -> int:
    if frame is None or len(frame) == 0 or len(frame) & 1:
        raise InvalidArgumentError("MDCT frame length must be a positive even number.")
    return len(frame) // 2


def _validate_spectrum(spectrum: Sequence[float]) -> int:
    if spectrum is None or len(spectrum) == 0:
        raise InvalidArgumentError("MDCT spectrum must not be empty.")
    return len(spectrum)


__all__ = ["forward", "forward_fast", "inverse", "inverse_fast", "sine_window"]
