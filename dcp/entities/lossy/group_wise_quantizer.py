"""Group-wise tensor quantization with int4, int3 and NF4 grids plus outlier lanes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

from dcp.entities.lossy._numeric import java_max_f32, java_round_float, to_f32
from dcp.errors import InvalidArgumentError

_F32_MAX = 3.4028234663852886e38
_NF4_LEVELS: tuple[float, ...] = tuple(
    to_f32(value)
    for value in (
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    )
)


class GroupWiseQuantizer:
    """Group-wise float32 quantizer with sparse outlier escape lanes."""

    class Format(IntEnum):
        """Quantization grid."""

        INT4 = 0
        INT3 = 1
        NF4 = 2

    @dataclass(frozen=True)
    class Quantized:
        """Immutable quantized representation."""

        value_count: int
        group_size: int
        format: GroupWiseQuantizer.Format
        outlier_limit: int
        scales: tuple[float, ...]
        codes: tuple[int, ...]
        outlier_counts: tuple[int, ...]
        outlier_indices: tuple[int, ...]
        outlier_values: tuple[float, ...]

        @property
        def group_count(self) -> int:
            return len(self.scales)

    @staticmethod
    def quantize(
        values: Sequence[float],
        group_size: int,
        format: GroupWiseQuantizer.Format,
        outlier_limit: int,
    ) -> GroupWiseQuantizer.Quantized:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if format is None:
            raise InvalidArgumentError("Format must not be null.")
        if group_size <= 0:
            raise InvalidArgumentError(f"Group size must be positive: {group_size}")
        if outlier_limit < 0:
            raise InvalidArgumentError(f"Outlier limit must be non-negative: {outlier_limit}")
        quantized_values = [to_f32(float(value)) for value in values]
        value_count = len(quantized_values)
        group_count = 0 if value_count == 0 else (value_count + group_size - 1) // group_size
        scales = [0.0] * group_count
        codes = [0] * value_count
        outlier_counts = [0] * group_count
        outlier_indices = [0] * value_count
        outlier_values = [0.0] * value_count
        maximum_quantized = 3 if format == GroupWiseQuantizer.Format.INT3 else 7
        for group in range(group_count):
            start = group * group_size
            end = min(value_count, start + group_size)
            length = end - start
            is_outlier = [False] * length
            outlier_position = 0
            for _ in range(min(outlier_limit, length)):
                best = -1
                best_abs = 0.0
                for index in range(length):
                    if is_outlier[index]:
                        continue
                    magnitude = abs(quantized_values[start + index])
                    if magnitude > best_abs:
                        best_abs = magnitude
                        best = index
                if best < 0 or best_abs == 0.0:
                    break
                is_outlier[best] = True
                flat_index = start + best
                outlier_indices[start + outlier_position] = flat_index
                outlier_values[start + outlier_position] = quantized_values[flat_index]
                outlier_position += 1
            outlier_counts[group] = outlier_position
            maximum = 0.0
            for index in range(length):
                if not is_outlier[index]:
                    maximum = java_max_f32(maximum, abs(quantized_values[start + index]))
            if format == GroupWiseQuantizer.Format.NF4:
                scales[group] = maximum
                for index in range(length):
                    if is_outlier[index]:
                        continue
                    normalized = 0.0 if maximum == 0.0 else to_f32(quantized_values[start + index] / maximum)
                    codes[start + index] = GroupWiseQuantizer._nearest_nf4_index(normalized)
            else:
                scale = 0.0 if maximum == 0.0 else to_f32(maximum / maximum_quantized)
                scales[group] = scale
                for index in range(length):
                    if is_outlier[index]:
                        continue
                    if scale == 0.0:
                        quantized = 0
                    else:
                        ratio = to_f32(quantized_values[start + index] / scale)
                        rounded = java_round_float(ratio)
                        quantized = max(-maximum_quantized, min(maximum_quantized, rounded))
                    codes[start + index] = quantized
        return GroupWiseQuantizer.Quantized(
            value_count=value_count,
            group_size=group_size,
            format=format,
            outlier_limit=outlier_limit,
            scales=tuple(scales),
            codes=tuple(codes),
            outlier_counts=tuple(outlier_counts),
            outlier_indices=tuple(outlier_indices),
            outlier_values=tuple(outlier_values),
        )

    @staticmethod
    def dequantize(quantized: GroupWiseQuantizer.Quantized) -> list[float]:
        if quantized is None:
            raise InvalidArgumentError("Quantized values must not be null.")
        result = [0.0] * quantized.value_count
        for group in range(quantized.group_count):
            start = group * quantized.group_size
            end = min(quantized.value_count, start + quantized.group_size)
            scale = quantized.scales[group]
            for index in range(start, end):
                if quantized.format == GroupWiseQuantizer.Format.NF4:
                    result[index] = to_f32(_NF4_LEVELS[quantized.codes[index] & 0xFF] * scale)
                else:
                    result[index] = to_f32(quantized.codes[index] * scale)
            for entry in range(quantized.outlier_counts[group]):
                flat = start + entry
                result[quantized.outlier_indices[flat]] = quantized.outlier_values[flat]
        return result

    @staticmethod
    def _nearest_nf4_index(value: float) -> int:
        best = 0
        best_distance = _F32_MAX
        for index, level in enumerate(_NF4_LEVELS):
            distance = abs(to_f32(value - level))
            if distance < best_distance:
                best_distance = distance
                best = index
        return best
