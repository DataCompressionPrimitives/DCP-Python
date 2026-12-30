"""Range Asymmetric Numeral Systems (rANS) codec for byte arrays."""

from __future__ import annotations

from typing import List, Optional, Tuple

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import AnsFrequencyTable
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream

RANS_L = 1 << 23
_SCALE_BITS = AnsFrequencyTable.SCALE_BITS
_TOTAL_FREQUENCY = AnsFrequencyTable.TOTAL_FREQUENCY


def build_ans_tables(data: bytes) -> Tuple[List[int], List[int], List[int]]:
    counts: List[int] = [0] * 256
    for value in data:
        counts[value & 0xFF] += 1
    frequencies = AnsFrequencyTable.normalize(counts, len(data))
    cumulative: List[int] = [0] * 256
    present_symbols: List[int] = []
    cumulative_sum = 0
    for symbol in range(256):
        cumulative[symbol] = cumulative_sum
        if frequencies[symbol] > 0:
            present_symbols.append(symbol)
        cumulative_sum += frequencies[symbol]
    if cumulative_sum != _TOTAL_FREQUENCY:
        raise InvalidStateError("ANS frequency table does not sum to total.")
    return frequencies, cumulative, present_symbols


def write_ans_header(output: BitOutputStream, frequencies: List[int], present_symbols: List[int]) -> None:
    output.write_byte((len(present_symbols) >> 8) & 0xFF)
    output.write_byte(len(present_symbols) & 0xFF)
    for symbol in present_symbols:
        output.write_byte(symbol & 0xFF)
        output.write_byte((frequencies[symbol] >> 8) & 0xFF)
        output.write_byte(frequencies[symbol] & 0xFF)


def read_ans_header(input_stream: BitInputStream) -> Tuple[List[int], List[int]]:
    present_count = ((input_stream.read_byte() & 0xFF) << 8) | (input_stream.read_byte() & 0xFF)
    if present_count < 1 or present_count > 256:
        raise InvalidArgumentError(f"Frequency symbol count out of range. Count: {present_count}")
    frequencies: List[int] = [0] * 256
    for _ in range(present_count):
        symbol = input_stream.read_byte() & 0xFF
        frequency = ((input_stream.read_byte() & 0xFF) << 8) | (input_stream.read_byte() & 0xFF)
        if frequency < 1 or frequency > _TOTAL_FREQUENCY:
            raise InvalidArgumentError(f"Frequency out of range for symbol {symbol}: {frequency}")
        frequencies[symbol] = frequency
    cumulative: List[int] = [0] * 256
    cumulative_sum = 0
    for symbol in range(256):
        cumulative[symbol] = cumulative_sum
        cumulative_sum += frequencies[symbol]
    if cumulative_sum != _TOTAL_FREQUENCY:
        raise InvalidArgumentError("Serialized frequency table is invalid.")
    return frequencies, cumulative


class AnsCodec(ByteCodec, BufferingBitStreamCodec):
    """Range ANS codec with a serialized normalized frequency table."""

    RANS_L = RANS_L

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "ANS")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input_stream, length)
        frequencies, cumulative, present_symbols = build_ans_tables(data)
        write_ans_header(output, frequencies, present_symbols)
        state = RANS_L
        emitted: List[int] = []
        for index in range(len(data) - 1, -1, -1):
            symbol = data[index] & 0xFF
            frequency = frequencies[symbol]
            cumulative_frequency = cumulative[symbol]
            maximum_state = ((RANS_L >> _SCALE_BITS) << 8) * frequency
            while state >= maximum_state:
                emitted.append(state & 0xFF)
                state >>= 8
            state = ((state // frequency) << _SCALE_BITS) + (state % frequency) + cumulative_frequency
        for shift in (24, 16, 8, 0):
            output.write_byte((state >> shift) & 0xFF)
        for value in reversed(emitted):
            output.write_byte(value & 0xFF)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("ANS length hint must be non-negative.")
        if hint == 0:
            return
        frequencies, cumulative = read_ans_header(input_stream)
        state = 0
        for _ in range(4):
            state = (state << 8) | (input_stream.read_byte() & 0xFF)
        if state < RANS_L:
            raise InvalidArgumentError("ANS initial state is invalid.")
        for _ in range(hint):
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


__all__ = ["AnsCodec", "RANS_L"]
