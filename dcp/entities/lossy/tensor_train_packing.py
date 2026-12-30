"""Matrix-product-state (tensor-train) core packing and contraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_double,
    read_int,
    write_double,
    write_int,
)
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAX_INT = (1 << 31) - 1


class TensorTrainPacking:
    """Pack, unpack and contract rank-3 tensor-train cores."""

    @dataclass(frozen=True, init=False)
    class Core:
        """Immutable rank-3 MPS core in row-major ``[left, physical, right]`` order."""

        left_rank: int
        physical_size: int
        right_rank: int
        values: tuple[float, ...]

        def __init__(
            self,
            left_rank: int,
            physical_size: int,
            right_rank: int,
            values: Sequence[float],
        ) -> None:
            if left_rank <= 0 or physical_size <= 0 or right_rank <= 0:
                raise InvalidArgumentError("Core dimensions must be positive.")
            if values is None or len(values) != left_rank * physical_size * right_rank:
                raise InvalidArgumentError("Core value count does not match dimensions.")
            object.__setattr__(self, "left_rank", left_rank)
            object.__setattr__(self, "physical_size", physical_size)
            object.__setattr__(self, "right_rank", right_rank)
            object.__setattr__(self, "values", tuple(float(value) for value in values))

        def value(self, left: int, physical: int, right: int) -> float:
            if (
                left < 0
                or left >= self.left_rank
                or physical < 0
                or physical >= self.physical_size
                or right < 0
                or right >= self.right_rank
            ):
                raise IndexOutOfBoundsError("Core index out of bounds.")
            return self.values[(left * self.physical_size + physical) * self.right_rank + right]

    @staticmethod
    def pack(output: BitOutputStream, cores: Sequence[TensorTrainPacking.Core]) -> None:
        if output is None:
            raise InvalidArgumentError("Output must not be null.")
        if cores is None:
            raise InvalidArgumentError("Cores must not be null.")
        write_int(output, len(cores))
        for core in cores:
            if core is None:
                raise InvalidArgumentError("Core must not be null.")
            write_int(output, core.left_rank)
            write_int(output, core.physical_size)
            write_int(output, core.right_rank)
            for value in core.values:
                write_double(output, value)

    @staticmethod
    def unpack(input_stream: BitInputStream) -> list[TensorTrainPacking.Core]:
        if input_stream is None:
            raise InvalidArgumentError("Input must not be null.")
        core_count = read_int(input_stream)
        if core_count < 0:
            raise InvalidArgumentError("Negative tensor-train core count.")
        cores: list[TensorTrainPacking.Core] = []
        for _ in range(core_count):
            left_rank = read_int(input_stream)
            physical_size = read_int(input_stream)
            right_rank = read_int(input_stream)
            if left_rank <= 0 or physical_size <= 0 or right_rank <= 0:
                raise InvalidArgumentError("Invalid tensor-train core dimensions.")
            value_count = left_rank * physical_size * right_rank
            if value_count > _MAX_INT:
                raise InvalidArgumentError("Tensor-train core is too large.")
            values = [read_double(input_stream) for _ in range(value_count)]
            cores.append(TensorTrainPacking.Core(left_rank, physical_size, right_rank, values))
        return cores

    @staticmethod
    def contract(cores: Sequence[TensorTrainPacking.Core]) -> list[float]:
        if cores is None:
            raise InvalidArgumentError("Cores must not be null.")
        if len(cores) == 0:
            return []
        TensorTrainPacking._validate_cores(cores)
        return TensorTrainPacking._contract_general(cores)

    @staticmethod
    def contract_at(cores: Sequence[TensorTrainPacking.Core], coordinates: Sequence[int]) -> float:
        if cores is None:
            raise InvalidArgumentError("Cores must not be null.")
        if coordinates is None:
            raise InvalidArgumentError("Coordinates must not be null.")
        if len(cores) == 0 or len(coordinates) != len(cores):
            raise InvalidArgumentError("One coordinate per core is required.")
        TensorTrainPacking._validate_cores(cores)
        state = [1.0]
        current_rank = 1
        for core_index, core in enumerate(cores):
            physical = coordinates[core_index]
            if physical < 0 or physical >= core.physical_size:
                raise IndexOutOfBoundsError(f"Tensor-train coordinate out of range at core {core_index}: {physical}")
            next_state = [0.0] * core.right_rank
            for left in range(current_rank):
                state_value = state[left]
                if state_value == 0.0:
                    continue
                for right in range(core.right_rank):
                    next_state[right] += state_value * core.value(left, physical, right)
            state = next_state
            current_rank = core.right_rank
        return state[0]

    @staticmethod
    def _validate_cores(cores: Sequence[TensorTrainPacking.Core]) -> None:
        for index, core in enumerate(cores):
            if core is None:
                raise InvalidArgumentError("Core must not be null.")
            if index == 0 and core.left_rank != 1:
                raise InvalidArgumentError("First MPS core left rank must be 1.")
            if index > 0 and core.left_rank != cores[index - 1].right_rank:
                raise InvalidArgumentError("Adjacent MPS core ranks do not match.")
        if cores[-1].right_rank != 1:
            raise InvalidArgumentError("Last MPS core right rank must be 1.")

    @staticmethod
    def _contract_general(cores: Sequence[TensorTrainPacking.Core]) -> list[float]:
        maximum_state_size = 1
        accumulated_dimensions = 1
        for core in cores:
            next_dimensions = accumulated_dimensions * core.physical_size
            next_state_size = next_dimensions * core.right_rank
            if next_dimensions > _MAX_INT or next_state_size > _MAX_INT:
                raise InvalidArgumentError("Tensor-train contraction state is too large.")
            accumulated_dimensions = next_dimensions
            maximum_state_size = max(maximum_state_size, next_state_size)
        state = [0.0] * maximum_state_size
        next_state = [0.0] * maximum_state_size
        state[0] = 1.0
        accumulated_dimensions = 1
        current_rank = 1
        current_state_size = 1
        for core in cores:
            physical = core.physical_size
            next_state_size = accumulated_dimensions * physical * core.right_rank
            next_state[:next_state_size] = [0.0] * next_state_size
            for prefix in range(accumulated_dimensions):
                for physical_value in range(physical):
                    for left in range(current_rank):
                        state_value = state[prefix * current_rank + left]
                        if state_value == 0.0:
                            continue
                        base = (prefix * physical + physical_value) * core.right_rank
                        for right in range(core.right_rank):
                            next_state[base + right] += state_value * core.value(left, physical_value, right)
            accumulated_dimensions *= physical
            current_rank = core.right_rank
            current_state_size = next_state_size
            state, next_state = next_state, state
        return state[:current_state_size]
