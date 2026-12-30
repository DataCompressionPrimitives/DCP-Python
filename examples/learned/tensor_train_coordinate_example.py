"""Coordinate function stored as quantized tensor-train cores and evaluated by contraction."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from dcp.entities.lossy import GroupWiseQuantizer, TensorTrainPacking
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

_GRID_SIZE = 16
_RANK = 3
_GROUP_SIZE = 16
_QUERY_X = (0, 3, 8, 12, 15, 5)
_QUERY_Y = (0, 7, 8, 4, 15, 11)


@dataclass(frozen=True)
class TensorTrainResult:
    """Summary of tensor-train quantization, packing and coordinate queries."""

    grid_size: int
    parameter_count: int
    packed_bytes: int
    query_count: int
    max_abs_error: float
    core_versus_dense_error: float
    pack_round_trip: bool


def _to_float32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def _coordinate(index: int) -> float:
    return -1.0 + 2.0 * index / (_GRID_SIZE - 1)


def _coordinate_function(x: float, y: float) -> float:
    return 0.5 + 0.75 * x * y + 0.25 * math.sin(math.pi * x) * math.cos(math.pi * y)


def _first_core_values() -> list[float]:
    values = [0.0] * (_GRID_SIZE * _RANK)
    for x_index in range(_GRID_SIZE):
        x = _coordinate(x_index)
        values[x_index * _RANK] = 0.5
        values[x_index * _RANK + 1] = x
        values[x_index * _RANK + 2] = 0.25 * math.sin(math.pi * x)
    return values


def _second_core_values() -> list[float]:
    values = [0.0] * (_RANK * _GRID_SIZE)
    for y_index in range(_GRID_SIZE):
        y = _coordinate(y_index)
        values[y_index] = 1.0
        values[_GRID_SIZE + y_index] = 0.75 * y
        values[2 * _GRID_SIZE + y_index] = math.cos(math.pi * y)
    return values


def _quantize_core(core: TensorTrainPacking.Core) -> TensorTrainPacking.Core:
    float_values = [_to_float32(value) for value in core.values]
    quantized = GroupWiseQuantizer.quantize(
        float_values,
        _GROUP_SIZE,
        GroupWiseQuantizer.Format.INT4,
        0,
    )
    restored = GroupWiseQuantizer.dequantize(quantized)
    values = [float(value) for value in restored]
    return TensorTrainPacking.Core(
        core.left_rank,
        core.physical_size,
        core.right_rank,
        values,
    )


def run() -> TensorTrainResult:
    """Run the tensor-train coordinate demo and return its summary."""

    first = TensorTrainPacking.Core(1, _GRID_SIZE, _RANK, _first_core_values())
    second = TensorTrainPacking.Core(_RANK, _GRID_SIZE, 1, _second_core_values())
    quantized = [_quantize_core(first), _quantize_core(second)]
    output = ByteArrayBitOutputStream()
    TensorTrainPacking.pack(output, quantized)
    packed = output.to_bytes()
    unpacked = TensorTrainPacking.unpack(ByteArrayBitInputStream(packed))
    pack_round_trip = len(unpacked) == len(quantized) and all(
        expected.values == actual.values for expected, actual in zip(quantized, unpacked)
    )
    dense = TensorTrainPacking.contract(unpacked)
    max_abs_error = 0.0
    core_versus_dense_error = 0.0
    for query in range(len(_QUERY_X)):
        x_index = _QUERY_X[query]
        y_index = _QUERY_Y[query]
        expected = _coordinate_function(_coordinate(x_index), _coordinate(y_index))
        via_core = TensorTrainPacking.contract_at(unpacked, [x_index, y_index])
        via_dense = dense[x_index * _GRID_SIZE + y_index]
        max_abs_error = max(max_abs_error, abs(expected - via_core))
        core_versus_dense_error = max(core_versus_dense_error, abs(via_core - via_dense))
    parameter_count = (
        first.left_rank * first.physical_size * first.right_rank
        + second.left_rank * second.physical_size * second.right_rank
    )
    return TensorTrainResult(
        grid_size=_GRID_SIZE,
        parameter_count=parameter_count,
        packed_bytes=len(packed),
        query_count=len(_QUERY_X),
        max_abs_error=max_abs_error,
        core_versus_dense_error=core_versus_dense_error,
        pack_round_trip=pack_round_trip,
    )


__all__ = ["TensorTrainResult", "run"]
