"""Interleaved multi-state rANS codec for byte arrays."""

from __future__ import annotations

from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.codes.statistical.ans_codec import (
    RANS_L,
    build_ans_tables,
    read_ans_header,
    write_ans_header,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAXIMUM_LANES = 8
_SCALE_BITS = 12
_TOTAL_FREQUENCY = 1 << _SCALE_BITS


class InterleavedAnsCodec(ByteCodec, BufferingBitStreamCodec):
    """Interleaved rANS codec sharing the ANS frequency table format."""

    def __init__(self, lanes: int = 2) -> None:
        if lanes < 1 or lanes > _MAXIMUM_LANES:
            raise InvalidArgumentError(f"ANS lanes must be in range 1-{_MAXIMUM_LANES}")
        self._lanes = lanes

    @property
    def lanes(self) -> int:
        return self._lanes

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Interleaved ANS")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input_stream, length)
        frequencies, cumulative, present_symbols = build_ans_tables(data)
        write_ans_header(output, frequencies, present_symbols)
        states = [RANS_L] * self._lanes
        emitted: List[int] = []
        for index in range(len(data) - 1, -1, -1):
            lane = index % self._lanes
            symbol = data[index] & 0xFF
            frequency = frequencies[symbol]
            cumulative_frequency = cumulative[symbol]
            maximum_state = ((RANS_L >> _SCALE_BITS) << 8) * frequency
            state = states[lane]
            while state >= maximum_state:
                emitted.append(state & 0xFF)
                state >>= 8
            state = ((state // frequency) << _SCALE_BITS) + (state % frequency) + cumulative_frequency
            states[lane] = state
        for lane in range(self._lanes):
            state = states[lane]
            for shift in (24, 16, 8, 0):
                output.write_byte((state >> shift) & 0xFF)
        for value in reversed(emitted):
            output.write_byte(value & 0xFF)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("Interleaved ANS length hint must be non-negative.")
        if hint == 0:
            return
        frequencies, cumulative = read_ans_header(input_stream)
        states: List[int] = []
        for _ in range(self._lanes):
            state = 0
            for _ in range(4):
                state = (state << 8) | (input_stream.read_byte() & 0xFF)
            if state < RANS_L:
                raise InvalidArgumentError("ANS initial state is invalid.")
            states.append(state)
        for index in range(hint):
            lane = index % self._lanes
            state = states[lane]
            slot = state & (_TOTAL_FREQUENCY - 1)
            symbol = 0
            while symbol < 256 and slot >= cumulative[symbol] + frequencies[symbol]:
                symbol += 1
            if symbol >= 256 or frequencies[symbol] == 0:
                raise InvalidArgumentError(f"ANS slot has no symbol. Slot: {slot}")
            output.write_byte(symbol)
            state = frequencies[symbol] * (state >> _SCALE_BITS) + (slot - cumulative[symbol])
            while state < RANS_L:
                state = (state << 8) | (input_stream.read_byte() & 0xFF)
            states[lane] = state


__all__ = ["InterleavedAnsCodec"]
