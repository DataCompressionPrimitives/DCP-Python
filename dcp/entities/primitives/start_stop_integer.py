"""Start-Stop (start-step-stop) coded non-negative integer primitive."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long

_LONG_MAX = (1 << 63) - 1


def _validate_value(value: int) -> None:
    if value < 0:
        raise InvalidArgumentError(f"Unsigned numbers cannot be negative. Value: {value}")
    if value > _LONG_MAX:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {_LONG_MAX}. Value: {value}")


def _resolve_step_bits(step_bits: Sequence[int] | int | None, extra_step_bits: tuple[int, ...]) -> tuple[int, ...]:
    if step_bits is None:
        resolved: tuple[int, ...] = ()
    elif isinstance(step_bits, int):
        resolved = (step_bits,) + extra_step_bits
    else:
        resolved = tuple(step_bits) + extra_step_bits
    if not resolved:
        raise InvalidArgumentError("At least one step width is required.")
    return resolved


def _build_stages(
    step_bits: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if not step_bits:
        raise InvalidArgumentError("At least one step width is required.")
    widths: list[int] = []
    minimums: list[int] = []
    maximums: list[int] = []
    cumulative_width = 0
    cumulative_offset = 0
    stage_count = len(step_bits)
    for stage_index, step in enumerate(step_bits):
        if step < 0:
            raise InvalidArgumentError(f"Step width cannot be negative. Step: {step}")
        if cumulative_width + step > 63:
            raise InvalidArgumentError(f"Cumulative width cannot exceed 63. Width: {cumulative_width + step}")
        cumulative_width += step
        widths.append(cumulative_width)
        minimums.append(cumulative_offset)
        last_stage = stage_index == stage_count - 1
        if cumulative_width == 63:
            if not last_stage:
                raise InvalidArgumentError("A non-final Start-Stop stage cannot have width 63.")
            maximums.append(_LONG_MAX)
        else:
            range_size = 1 << cumulative_width
            minimum = cumulative_offset
            if not last_stage:
                cumulative_offset = minimum + range_size
                if cumulative_offset > _LONG_MAX:
                    raise InvalidArgumentError("Start-Stop stage ranges overflow.")
            maximum = minimum + range_size - 1
            if maximum > _LONG_MAX:
                raise InvalidArgumentError("Start-Stop stage ranges overflow.")
            maximums.append(maximum)
    return tuple(widths), tuple(minimums), tuple(maximums)


def _prefix_length(stage_index: int, stage_count: int) -> int:
    if stage_index == stage_count - 1:
        return stage_count - 1
    return stage_index + 1


class StartStopInteger(BitStreamSerializable):
    """Start-Stop-coded non-negative integer."""

    __slots__ = (
        "_maximums",
        "_minimums",
        "_step_bits",
        "_value",
        "_widths",
    )

    def __init__(
        self,
        value: int | Sequence[int] = 0,
        step_bits: Sequence[int] | int | None = None,
        *extra_step_bits: int,
    ) -> None:
        if isinstance(value, int):
            actual_value = value
            resolved = _resolve_step_bits(step_bits, extra_step_bits)
        else:
            actual_value = 0
            resolved = _resolve_step_bits(value, ())
        _validate_value(actual_value)
        widths, minimums, maximums = _build_stages(resolved)
        if actual_value > maximums[-1]:
            raise InvalidArgumentError(
                f"Value does not fit in Start-Stop stages. Value: {actual_value} Maximum: {maximums[-1]}"
            )
        self._value = actual_value
        self._step_bits = resolved
        self._widths = widths
        self._minimums = minimums
        self._maximums = maximums

    @property
    def value(self) -> int:
        return self._value

    @property
    def step_bits(self) -> tuple[int, ...]:
        return self._step_bits

    @property
    def size_in_bits(self) -> int:
        stage_index = self._find_stage(self._value)
        return _prefix_length(stage_index, len(self._step_bits)) + self._widths[stage_index]

    def _find_stage(self, value: int) -> int:
        for stage_index, maximum in enumerate(self._maximums):
            if value <= maximum:
                return stage_index
        raise InvalidArgumentError("Value does not fit in Start-Stop stages.")

    @staticmethod
    def size_in_bits_for_value(
        value: int,
        step_bits: Sequence[int] | int | None = None,
        *extra_step_bits: int,
    ) -> int:
        resolved = _resolve_step_bits(step_bits, extra_step_bits)
        probe = StartStopInteger(value, resolved)
        stage_index = probe._find_stage(value)
        return _prefix_length(stage_index, len(resolved)) + probe._widths[stage_index]

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        step_bits: Sequence[int] | int | None = None,
        *extra_step_bits: int,
    ) -> StartStopInteger:
        resolved = _resolve_step_bits(step_bits, extra_step_bits)
        widths, minimums, maximums = _build_stages(resolved)
        stage_count = len(resolved)
        if stage_count == 1:
            stage_index = 0
        else:
            zero_count = 0
            found_one = False
            while zero_count < stage_count - 1:
                if bool(bit_input_stream.read_bit()):
                    found_one = True
                    break
                zero_count += 1
            if found_one:
                if zero_count >= stage_count - 1:
                    raise InvalidArgumentError("Invalid Start-Stop prefix.")
                stage_index = zero_count
            else:
                stage_index = stage_count - 1
        data_value = read_unsigned_long(bit_input_stream, widths[stage_index])
        if data_value > _LONG_MAX - minimums[stage_index]:
            raise InvalidArgumentError("Start-Stop decoded value out of range.")
        decoded_value = minimums[stage_index] + data_value
        if decoded_value < 0 or decoded_value > maximums[stage_index]:
            raise InvalidArgumentError("Start-Stop decoded value out of range.")
        return cls(decoded_value, resolved)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        stage_index = self._find_stage(self._value)
        stage_count = len(self._step_bits)
        prefix_length = _prefix_length(stage_index, stage_count)
        if stage_index == stage_count - 1:
            for _ in range(prefix_length):
                bit_output_stream.write_bit(Bit.FALSE)
        else:
            for _ in range(prefix_length - 1):
                bit_output_stream.write_bit(Bit.FALSE)
            bit_output_stream.write_bit(Bit.TRUE)
        data_value = self._value - self._minimums[stage_index]
        write_unsigned_long(bit_output_stream, data_value, self._widths[stage_index])

    def __eq__(self, other: object) -> bool:
        if isinstance(other, StartStopInteger):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return False

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return f"StartStopInteger({self._value}, {self._step_bits})"


__all__ = ["StartStopInteger"]
