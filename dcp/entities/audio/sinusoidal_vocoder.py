"""Sinusoidal vocoder frame analysis, synthesis and compact parameter framing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.audio._bit_fields import read_unsigned_field, write_unsigned_field
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

MAXIMUM_SINUSOIDS = 64
_MAXIMUM_SAMPLE_RATE = 1_000_000
_AMPLITUDE_BITS = 16
_FREQUENCY_BITS = 32
_PHASE_BITS = 16
_COUNT_BITS = 8
_AMPLITUDE_QUANTIZATION_MAX = float((1 << _AMPLITUDE_BITS) - 1)
_PHASE_QUANTIZATION_MAX = float((1 << _PHASE_BITS) - 1)
_DECIHERTZ_PER_HERTZ = 10.0
_FULL_TURN = 2.0 * math.pi
_SHORT_MIN = -32768
_SHORT_MAX = 32767


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


@dataclass(frozen=True)
class Sinusoid:
    """A single sinusoidal component."""

    amplitude: float
    frequency_hz: float
    phase_radians: float

    def __post_init__(self) -> None:
        if not (self.amplitude >= 0.0) or math.isinf(self.amplitude):
            raise InvalidArgumentError("Amplitude must be finite and non-negative.")
        if not (self.frequency_hz >= 0.0) or math.isinf(self.frequency_hz):
            raise InvalidArgumentError("Frequency must be finite and non-negative.")
        if not math.isfinite(self.phase_radians):
            raise InvalidArgumentError("Phase must be finite.")


class Frame:
    """Immutable vocoder frame with sample metadata and sinusoid parameters."""

    def __init__(self, sample_rate: int, sample_count: int, sinusoids: Sequence[Sinusoid]) -> None:
        if sample_rate <= 0 or sample_rate > _MAXIMUM_SAMPLE_RATE:
            raise InvalidArgumentError(f"Sample rate must be in range 1-{_MAXIMUM_SAMPLE_RATE} Hz.")
        if sample_count <= 0:
            raise InvalidArgumentError("Sample count must be positive.")
        if sinusoids is None or len(sinusoids) > MAXIMUM_SINUSOIDS:
            raise InvalidArgumentError(f"Sinusoid list must not be null or exceed {MAXIMUM_SINUSOIDS} entries.")
        for sinusoid in sinusoids:
            if sinusoid is None:
                raise InvalidArgumentError("Sinusoid entries must not be null.")
        self._sample_rate = sample_rate
        self._sample_count = sample_count
        self._sinusoids = tuple(sinusoids)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def sinusoids(self) -> tuple[Sinusoid, ...]:
        return self._sinusoids

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Frame):
            return NotImplemented
        return (
            self._sample_rate == other._sample_rate
            and self._sample_count == other._sample_count
            and self._sinusoids == other._sinusoids
        )

    def __repr__(self) -> str:
        return (
            f"Frame(sample_rate={self._sample_rate!r}, sample_count={self._sample_count!r}, "
            f"sinusoids={self._sinusoids!r})"
        )


class SinusoidalVocoder:
    """Analyze, synthesize and bitstream-frame sinusoidal vocoder parameters."""

    MAXIMUM_SINUSOIDS = MAXIMUM_SINUSOIDS

    @staticmethod
    def analyze(samples: Sequence[int], sample_rate: int, sinusoid_count: int) -> Frame:
        """Analyze a frame of samples and select the strongest spectral peaks."""

        if samples is None or len(samples) == 0:
            raise InvalidArgumentError("Samples must not be null or empty.")
        if sample_rate <= 0 or sample_rate > _MAXIMUM_SAMPLE_RATE:
            raise InvalidArgumentError(f"Sample rate must be in range 1-{_MAXIMUM_SAMPLE_RATE} Hz.")
        length = len(samples)
        maximum_bins = length // 2 + 1
        if sinusoid_count < 1 or sinusoid_count > MAXIMUM_SINUSOIDS or sinusoid_count > maximum_bins:
            raise InvalidArgumentError("Invalid sinusoid count for the frame.")
        real = [0.0] * maximum_bins
        imaginary = [0.0] * maximum_bins
        for bin_index in range(maximum_bins):
            sum_real = 0.0
            sum_imaginary = 0.0
            for sample in range(length):
                angle = -2.0 * math.pi * bin_index * sample / length
                value = samples[sample]
                sum_real += value * math.cos(angle)
                sum_imaginary += value * math.sin(angle)
            real[bin_index] = sum_real
            imaginary[bin_index] = sum_imaginary
        magnitude = [math.hypot(real[bin_index], imaginary[bin_index]) for bin_index in range(maximum_bins)]
        peaks: list[int] = []
        for bin_index in range(maximum_bins):
            left = magnitude[bin_index - 1] if bin_index > 0 else -1.0
            right = magnitude[bin_index + 1] if bin_index + 1 < maximum_bins else -1.0
            if magnitude[bin_index] > 0.0 and magnitude[bin_index] >= left and magnitude[bin_index] >= right:
                peaks.append(bin_index)
        peaks.sort(key=lambda bin_index: (-magnitude[bin_index], bin_index))
        selected: list[int] = []
        for bin_index in peaks:
            if len(selected) >= sinusoid_count:
                break
            if any(abs(existing - bin_index) <= 1 for existing in selected):
                continue
            selected.append(bin_index)
        if len(selected) < sinusoid_count:
            for bin_index in peaks:
                if len(selected) >= sinusoid_count:
                    break
                if bin_index not in selected:
                    selected.append(bin_index)
        sinusoids: list[Sinusoid] = []
        for bin_index in selected:
            scale = 1.0 / length if bin_index == 0 or bin_index == maximum_bins - 1 else 2.0 / length
            amplitude = magnitude[bin_index] * scale
            frequency = bin_index * sample_rate / length
            phase = math.atan2(imaginary[bin_index], real[bin_index])
            sinusoids.append(Sinusoid(amplitude, frequency, phase))
        return Frame(sample_rate, length, sinusoids)

    @staticmethod
    def synthesize(frame: Frame) -> list[int]:
        """Regenerate 16-bit samples from a frame's sinusoidal parameters."""

        if frame is None:
            raise InvalidArgumentError("Frame must not be null.")
        sinusoids = frame.sinusoids
        samples = [0] * frame.sample_count
        for sample in range(frame.sample_count):
            total = 0.0
            for sinusoid in sinusoids:
                angle = 2.0 * math.pi * sinusoid.frequency_hz * sample / frame.sample_rate + sinusoid.phase_radians
                total += sinusoid.amplitude * math.cos(angle)
            rounded = _java_round(total)
            samples[sample] = max(_SHORT_MIN, min(_SHORT_MAX, rounded))
        return samples

    @staticmethod
    def encode_to(output: BitOutputStream, frame: Frame) -> None:
        """Write a frame's quantized parameters to ``output``."""

        if output is None:
            raise InvalidArgumentError("Output must not be null.")
        if frame is None:
            raise InvalidArgumentError("Frame must not be null.")
        write_unsigned_field(output, frame.sample_rate, _FREQUENCY_BITS)
        write_unsigned_field(output, frame.sample_count, _FREQUENCY_BITS)
        sinusoids = frame.sinusoids
        write_unsigned_field(output, len(sinusoids), _COUNT_BITS)
        for sinusoid in sinusoids:
            amplitude = _java_round(min(_AMPLITUDE_QUANTIZATION_MAX, sinusoid.amplitude))
            frequency = _java_round(sinusoid.frequency_hz * _DECIHERTZ_PER_HERTZ)
            wrapped_phase = sinusoid.phase_radians - 2.0 * math.pi * math.floor(
                (sinusoid.phase_radians + math.pi) / (2.0 * math.pi)
            )
            phase = _java_round((wrapped_phase + math.pi) / _FULL_TURN * _PHASE_QUANTIZATION_MAX) & int(
                _PHASE_QUANTIZATION_MAX
            )
            write_unsigned_field(output, amplitude, _AMPLITUDE_BITS)
            write_unsigned_field(output, frequency, _FREQUENCY_BITS)
            write_unsigned_field(output, phase, _PHASE_BITS)

    @staticmethod
    def decode_from(input_stream: BitInputStream) -> Frame:
        """Read a quantized frame from ``input_stream``."""

        if input_stream is None:
            raise InvalidArgumentError("Input must not be null.")
        sample_rate = read_unsigned_field(input_stream, _FREQUENCY_BITS)
        sample_count = read_unsigned_field(input_stream, _FREQUENCY_BITS)
        count = read_unsigned_field(input_stream, _COUNT_BITS)
        if count > MAXIMUM_SINUSOIDS:
            raise InvalidArgumentError("Encoded sinusoid count exceeds the maximum.")
        sinusoids: list[Sinusoid] = []
        for _ in range(count):
            amplitude = float(read_unsigned_field(input_stream, _AMPLITUDE_BITS))
            frequency = read_unsigned_field(input_stream, _FREQUENCY_BITS) / _DECIHERTZ_PER_HERTZ
            phase_value = read_unsigned_field(input_stream, _PHASE_BITS)
            phase = phase_value * _FULL_TURN / _PHASE_QUANTIZATION_MAX - math.pi
            sinusoids.append(Sinusoid(amplitude, frequency, phase))
        return Frame(sample_rate, sample_count, sinusoids)


SinusoidalVocoder.Sinusoid = Sinusoid  # type: ignore[attr-defined]
SinusoidalVocoder.Frame = Frame  # type: ignore[attr-defined]
