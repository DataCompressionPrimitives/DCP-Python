"""Matryoshka ordered-prefix vector quantization honoring progressive layers."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.bit import ProgressiveHint
from dcp.entities.lossy._numeric import to_f32
from dcp.entities.lossy.group_wise_quantizer import GroupWiseQuantizer
from dcp.errors import InvalidArgumentError


class MatryoshkaVectorQuantizer:
    """Quantize nested prefixes independently with group-wise INT4 quantization."""

    @staticmethod
    def quantize(
        vector: Sequence[float],
        prefix_dimensions: Sequence[int],
        hint: ProgressiveHint,
    ) -> list[list[float]]:
        if vector is None:
            raise InvalidArgumentError("Vector must not be null.")
        if prefix_dimensions is None or len(prefix_dimensions) == 0:
            raise InvalidArgumentError("Prefix dimensions must not be null or empty.")
        if hint is None:
            raise InvalidArgumentError("Progressive hint must not be null.")
        previous = 0
        allowed_layers = 0
        for layer, dimension in enumerate(prefix_dimensions):
            if dimension <= previous or dimension > len(vector):
                raise InvalidArgumentError(f"Invalid prefix dimension at layer {layer}: {dimension}")
            previous = dimension
            if hint.allows_quality_layer(layer):
                allowed_layers += 1
        float_vector = [to_f32(float(value)) for value in vector]
        result: list[list[float]] = []
        for layer in range(allowed_layers):
            dimension = prefix_dimensions[layer]
            prefix = float_vector[:dimension]
            quantized = GroupWiseQuantizer.quantize(
                prefix,
                min(dimension, 64),
                GroupWiseQuantizer.Format.INT4,
                0,
            )
            result.append(GroupWiseQuantizer.dequantize(quantized))
        return result
