"""Sequence-axis KV-cache delta coding with per-channel int4 quantization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from dcp.entities.lossy._numeric import java_max_f32, java_round_float, to_f32
from dcp.errors import InvalidArgumentError

_MAXIMUM_QUANTIZED = 7


class KvCacheDeltaCodec:
    """Delta-code KV caches with per-channel scaling and outlier escape lanes."""

    @dataclass(frozen=True)
    class Hint:
        """Immutable cache configuration."""

        channels: int
        outlier_limit: int

        def __post_init__(self) -> None:
            if self.channels <= 0:
                raise InvalidArgumentError(f"Channels must be positive: {self.channels}")
            if self.outlier_limit < 0:
                raise InvalidArgumentError(f"Outlier limit must be non-negative: {self.outlier_limit}")

    @dataclass(frozen=True)
    class Result:
        """Immutable delta-coded cache result."""

        sequence_length: int
        channels: int
        outlier_limit: int
        channel_scales: tuple[float, ...]
        codes: tuple[int, ...]
        outlier_counts: tuple[int, ...]
        outlier_indices: tuple[int, ...]
        outlier_values: tuple[float, ...]

    @staticmethod
    def encode(values: Sequence[float], hint: Hint) -> Result:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if hint is None:
            raise InvalidArgumentError("Hint must not be null.")
        channels = hint.channels
        if len(values) % channels != 0:
            raise InvalidArgumentError("Value count must be a multiple of channels.")
        sequence_length = len(values) // channels
        outlier_limit = hint.outlier_limit
        float_values = [to_f32(float(value)) for value in values]
        deltas = [0.0] * len(float_values)
        for token in range(sequence_length):
            for channel in range(channels):
                index = token * channels + channel
                previous = 0.0 if token == 0 else float_values[index - channels]
                deltas[index] = to_f32(float_values[index] - previous)
        outlier_counts = [0] * sequence_length
        outlier_slots = sequence_length * outlier_limit
        outlier_indices = [0] * outlier_slots
        outlier_values = [0.0] * outlier_slots
        is_outlier = [False] * len(float_values)
        for token in range(sequence_length):
            base = token * channels
            found = 0
            for _ in range(min(outlier_limit, channels)):
                best = -1
                best_abs = 0.0
                for channel in range(channels):
                    index = base + channel
                    if is_outlier[index]:
                        continue
                    magnitude = abs(deltas[index])
                    if magnitude > best_abs:
                        best_abs = magnitude
                        best = index
                if best < 0 or best_abs == 0.0:
                    break
                is_outlier[best] = True
                slot = token * outlier_limit + found
                outlier_indices[slot] = best
                outlier_values[slot] = float_values[best]
                found += 1
            outlier_counts[token] = found
        scales = [0.0] * channels
        for channel in range(channels):
            maximum = 0.0
            for token in range(sequence_length):
                index = token * channels + channel
                if not is_outlier[index]:
                    maximum = java_max_f32(maximum, abs(deltas[index]))
            scales[channel] = to_f32(maximum / _MAXIMUM_QUANTIZED)
        codes = [0] * len(float_values)
        for token in range(sequence_length):
            for channel in range(channels):
                index = token * channels + channel
                if is_outlier[index]:
                    continue
                scale = scales[channel]
                if scale == 0.0:
                    continue
                ratio = to_f32(deltas[index] / scale)
                rounded = java_round_float(ratio)
                codes[index] = max(-_MAXIMUM_QUANTIZED, min(_MAXIMUM_QUANTIZED, rounded))
        return KvCacheDeltaCodec.Result(
            sequence_length=sequence_length,
            channels=channels,
            outlier_limit=outlier_limit,
            channel_scales=tuple(scales),
            codes=tuple(codes),
            outlier_counts=tuple(outlier_counts),
            outlier_indices=tuple(outlier_indices),
            outlier_values=tuple(outlier_values),
        )

    @staticmethod
    def decode(result: Result) -> list[float]:
        if result is None:
            raise InvalidArgumentError("Result must not be null.")
        channels = result.channels
        restored = [0.0] * (result.sequence_length * channels)
        for token in range(result.sequence_length):
            for channel in range(channels):
                index = token * channels + channel
                delta = to_f32(result.codes[index] * result.channel_scales[channel])
                previous = 0.0 if token == 0 else restored[index - channels]
                restored[index] = to_f32(previous + delta)
            for entry in range(result.outlier_counts[token]):
                slot = token * result.outlier_limit + entry
                index = result.outlier_indices[slot]
                restored[index] = result.outlier_values[slot]
        return restored
