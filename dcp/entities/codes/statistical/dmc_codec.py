"""Dynamic Markov Compression (DMC) codec for byte arrays."""

from __future__ import annotations

from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_CLONE_THRESHOLD = 1 << 9
_MAXIMUM_STATES = 1 << 16


class _State:
    __slots__ = ("zero_count", "one_count", "next_zero", "next_one")

    def __init__(
        self,
        zero_count: int = 1,
        one_count: int = 1,
        next_zero: int = 0,
        next_one: int = 0,
    ) -> None:
        self.zero_count = zero_count
        self.one_count = one_count
        self.next_zero = next_zero
        self.next_one = next_one


class _Model:
    __slots__ = ("states", "current_state", "total_states", "last_bit")

    def __init__(self) -> None:
        self.states: List[_State] = [_State()]
        self.current_state = 0
        self.total_states = 1
        self.last_bit = 0

    def current(self) -> _State:
        return self.states[self.current_state]

    def after_bit(self, bit: int) -> None:
        state = self.states[self.current_state]
        if bit == 0:
            state.zero_count += 1
        else:
            state.one_count += 1
        previous_state = self.current_state
        next_state_index = state.next_zero if bit == 0 else state.next_one
        self.current_state = next_state_index
        next_state = self.states[self.current_state]
        if next_state.zero_count + next_state.one_count >= _CLONE_THRESHOLD:
            if self.total_states < _MAXIMUM_STATES:
                clone = _State(
                    max(1, next_state.zero_count // 2),
                    max(1, next_state.one_count // 2),
                    next_state.next_zero,
                    next_state.next_one,
                )
                next_state.zero_count = max(1, next_state.zero_count - clone.zero_count)
                next_state.one_count = max(1, next_state.one_count - clone.one_count)
                self.states.append(clone)
                clone_index = len(self.states) - 1
                self.total_states += 1
                if bit == 0:
                    self.states[previous_state].next_zero = clone_index
                else:
                    self.states[previous_state].next_one = clone_index
                self.current_state = clone_index
            else:
                next_state.zero_count = (next_state.zero_count + 1) >> 1
                next_state.one_count = (next_state.one_count + 1) >> 1
        self.last_bit = bit


class DmcCodec(ByteCodec):
    """DMC codec with adaptive state cloning and arithmetic coding."""

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("DMC length hint must be non-negative.")
        if hint == 0:
            return
        model = _Model()
        encoder = ArithmeticCodingEngine.Encoder(output)
        for _ in range(hint):
            input_byte = input_stream.read_byte() & 0xFF
            for bit_index in range(7, -1, -1):
                bit = (input_byte >> bit_index) & 1
                state = model.current()
                zero_count = state.zero_count
                total = state.zero_count + state.one_count
                if bit == 0:
                    encoder.encode(0, zero_count, total)
                else:
                    encoder.encode(zero_count, total, total)
                model.after_bit(bit)
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, 32)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("DMC length hint must be non-negative.")
        if hint == 0:
            return
        model = _Model()
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        for _ in range(hint):
            value = 0
            for _ in range(8):
                state = model.current()
                zero_count = state.zero_count
                total = state.zero_count + state.one_count
                symbol_value = decoder.value(total)
                if symbol_value < zero_count:
                    bit = 0
                    decoder.update(0, zero_count, total)
                else:
                    bit = 1
                    decoder.update(zero_count, total, total)
                model.after_bit(bit)
                value = (value << 1) | bit
            output.write_byte(value)


__all__ = ["DmcCodec"]
