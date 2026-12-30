"""Simplified MP3-style audio encoder built on DCT, scalar quantization and range coding."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.codes import RangeCodec
from dcp.entities.lossy import ScalarQuantizer
from dcp.entities.primitives import UnsignedInteger
from dcp.entities.signal import DiscreteCosineTransform
from dcp.entities.specialized import WaveGenerator
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.example_metrics import snr as audio_snr
from examples.example_streams import decode as decode_stream
from examples.example_streams import encode as encode_stream

FRAME_SIZE = 576
MAGIC = b"DCPMP3\x01"

_INT32_MAX = (1 << 31) - 1
_SHORT_MIN = -32768
_SHORT_MAX = 32767


@dataclass(frozen=True)
class Mp3AudioSummary:
    """Summary of an encoded and decoded MP3-style audio clip."""

    samples: int
    encoded_bytes: int
    raw_pcm_bytes: int
    snr: float


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


def _clamp_int16(value: int) -> int:
    return max(_SHORT_MIN, min(_SHORT_MAX, value))


def _float32_bits(value: float) -> int:
    return int(struct.unpack(">I", struct.pack(">f", value))[0])


def _float32_from_bits(bits: int) -> float:
    return float(struct.unpack(">f", struct.pack(">I", bits))[0])


def sample_audio(sample_rate: int, sample_count: int) -> list[int]:
    """Synthesize a short harmonic test signal with an exponential envelope."""

    fundamental = WaveGenerator.generate_sine(sample_count, 220.0, float(sample_rate), 0.55)
    second_harmonic = WaveGenerator.generate_sine(sample_count, 440.0, float(sample_rate), 0.25)
    third_harmonic = WaveGenerator.generate_sine(sample_count, 880.0, float(sample_rate), 0.12)
    samples: list[int] = []
    for index in range(sample_count):
        envelope = 0.25 + 0.75 * math.exp(-3.0 * index / sample_rate)
        value = envelope * (fundamental[index] + second_harmonic[index] + third_harmonic[index])
        samples.append(_clamp_int16(_java_round(value * 22000.0)))
    return samples


def encode(samples: Sequence[int]) -> bytes:
    """Encode 16-bit samples as DCT granules with adaptive scalar and range coding."""

    if samples is None:
        raise InvalidArgumentError("Samples must not be null.")
    frame_count = (len(samples) + FRAME_SIZE - 1) // FRAME_SIZE
    output = ByteArrayBitOutputStream()
    output.write_bytes(MAGIC)
    UnsignedInteger(len(samples), 32).write_to(output)
    range_codec = RangeCodec()
    for frame in range(frame_count):
        samples_in_frame = [0.0] * FRAME_SIZE
        for offset in range(FRAME_SIZE):
            sample_index = frame * FRAME_SIZE + offset
            if sample_index < len(samples):
                samples_in_frame[offset] = float(samples[sample_index])
        normalized = DiscreteCosineTransform.forward(samples_in_frame)
        peak = 0.0
        for value in normalized:
            peak = max(peak, abs(value))
        step = peak / 127.0 if peak > 0.0 else 1.0
        quantized_values = ScalarQuantizer.quantize_values(normalized, step)
        quantized = bytearray(FRAME_SIZE)
        for index in range(FRAME_SIZE):
            value = quantized_values[index]
            if value < -128 or value > 127:
                raise InvalidStateError("Adaptive MP3 example quantization overflow.")
            quantized[index] = value & 0xFF
        compressed = encode_stream(range_codec, bytes(quantized))
        UnsignedInteger(_float32_bits(step), 32).write_to(output)
        UnsignedInteger(len(compressed), 32).write_to(output)
        output.write_bytes(compressed)
    return output.to_bytes()


def decode(encoded: bytes) -> list[int]:
    """Decode an MP3-style frame stream back to 16-bit samples."""

    if encoded is None:
        raise InvalidArgumentError("Encoded data must not be null.")
    input_stream = ByteArrayBitInputStream(encoded)
    magic = input_stream.read_bytes(len(MAGIC))
    if magic != MAGIC:
        raise InvalidArgumentError("Invalid MP3 example frame stream.")
    sample_count = UnsignedInteger.read_from(input_stream, 32).value
    if sample_count < 0 or sample_count > _INT32_MAX:
        raise InvalidArgumentError("MP3 sample count is out of range.")
    output = [0] * sample_count
    output_position = 0
    range_codec = RangeCodec()
    while output_position < sample_count:
        step_bits = UnsignedInteger.read_from(input_stream, 32).value
        step = _float32_from_bits(step_bits)
        payload_length = UnsignedInteger.read_from(input_stream, 32).value
        if payload_length < 0 or payload_length > _INT32_MAX:
            raise InvalidArgumentError("MP3 payload length is out of range.")
        compressed = input_stream.read_bytes(payload_length)
        quantized = decode_stream(range_codec, compressed, FRAME_SIZE)
        spectrum = ScalarQuantizer.dequantize_bytes(quantized, step)
        samples = DiscreteCosineTransform.inverse(spectrum)
        for sample in samples:
            if output_position >= sample_count:
                break
            output[output_position] = _clamp_int16(_java_round(sample))
            output_position += 1
    return output


def snr(original: Sequence[int], reconstructed: Sequence[int]) -> float:
    """Return the signal-to-noise ratio of an audio reconstruction in decibels."""

    return audio_snr(original, reconstructed)


def _truncating_division(value: int, divisor: int) -> int:
    if value < 0:
        return -((-value) // divisor)
    return value // divisor


def read_mono_wav(wav: bytes) -> list[int]:
    """Read an 8-bit or 16-bit PCM WAV file and mix it down to mono samples."""

    if wav is None or len(wav) < 12 or wav[:4] != b"RIFF":
        raise InvalidArgumentError("Invalid WAV header.")
    position = 12
    channels = 1
    bits_per_sample = 16
    data_start = -1
    data_length = 0
    while position + 8 <= len(wav):
        chunk_id = wav[position : position + 4]
        size = int.from_bytes(wav[position + 4 : position + 8], "little", signed=False)
        body = position + 8
        if chunk_id == b"fmt ":
            if body + 16 > len(wav):
                raise InvalidArgumentError("Unsupported WAV format.")
            channels = int.from_bytes(wav[body + 2 : body + 4], "little", signed=False)
            bits_per_sample = int.from_bytes(wav[body + 14 : body + 16], "little", signed=False)
        elif chunk_id == b"data":
            data_start = body
            data_length = min(size, len(wav) - body)
            break
        position = body + size + (size & 1)
    if data_start < 0 or (bits_per_sample != 8 and bits_per_sample != 16) or channels <= 0:
        raise InvalidArgumentError("Unsupported WAV format.")
    bytes_per_sample = bits_per_sample // 8
    frame_bytes = bytes_per_sample * channels
    sample_count = data_length // frame_bytes
    result: list[int] = []
    for index in range(sample_count):
        mixed = 0
        for channel in range(channels):
            offset = data_start + index * frame_bytes + channel * bytes_per_sample
            if bits_per_sample == 16:
                mixed += int.from_bytes(wav[offset : offset + 2], "little", signed=True)
            else:
                mixed += wav[offset] - 128
        result.append(_clamp_int16(_truncating_division(mixed, channels)))
    return result


def run() -> Mp3AudioSummary:
    """Run the synthetic MP3-style audio demo and return its summary."""

    original = sample_audio(8000, FRAME_SIZE * 4)
    encoded = encode(original)
    decoded = decode(encoded)
    return Mp3AudioSummary(
        samples=len(original),
        encoded_bytes=len(encoded),
        raw_pcm_bytes=len(original) * 2,
        snr=snr(original, decoded),
    )


__all__ = [
    "FRAME_SIZE",
    "MAGIC",
    "Mp3AudioSummary",
    "decode",
    "encode",
    "read_mono_wav",
    "run",
    "sample_audio",
    "snr",
]
