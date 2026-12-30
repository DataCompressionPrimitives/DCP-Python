"""Tabled asymmetric numeral systems (tANS) codec for byte arrays."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional

from dcp.entities.bit import BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.statistical._base import ByteCodec
from dcp.entities.entropy import AnsFrequencyTable
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream

_TABLE_LOG = AnsFrequencyTable.SCALE_BITS
_TABLE_SIZE = 1 << _TABLE_LOG
_TABLE_MASK = _TABLE_SIZE - 1
_BYTE_MASK = 0xFF


class SpreadMode(IntEnum):
    """Symbol placement strategy for the tANS state table."""

    FAST = 0
    CONTIGUOUS = 1


@dataclass(frozen=True)
class _DecodeTable:
    symbol: List[int]
    bits: List[int]
    base: List[int]


@dataclass(frozen=True)
class _EncodeEntry:
    base: int
    bits: int
    state: int


@dataclass(frozen=True)
class _EncodeTable:
    entries: List[List[_EncodeEntry]]


@dataclass(frozen=True)
class _BitGroup:
    value: int
    bits: int


_SpreadMode = SpreadMode


class TansCodec(ByteCodec, BufferingBitStreamCodec):
    """Table-based ANS codec with selectable symbol spreading."""

    SpreadMode = _SpreadMode

    def __init__(self, spread_mode: _SpreadMode = _SpreadMode.FAST) -> None:
        if spread_mode is None:
            raise InvalidArgumentError("Spread mode must not be null.")
        self._spread_mode: _SpreadMode = spread_mode

    @property
    def spread_mode(self) -> _SpreadMode:
        return self._spread_mode

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: Optional[int]) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "tANS")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input_stream, length)
        counts: List[int] = [0] * 256
        for value in data:
            counts[value & _BYTE_MASK] += 1
        frequencies = AnsFrequencyTable.normalize(counts, len(data))
        present_symbols = [symbol for symbol in range(256) if frequencies[symbol] > 0]
        _write_frequency_table(output, frequencies, present_symbols)
        symbol_table = _build_symbol_table(frequencies, self._spread_mode)
        decode_table = _build_decode_table(frequencies, symbol_table)
        encode_table = _build_encode_table(decode_table)
        state = 0
        groups: List[_BitGroup] = []
        for index in range(len(data) - 1, -1, -1):
            symbol = data[index] & _BYTE_MASK
            entry = _find_encode_entry(encode_table.entries[symbol], state)
            groups.append(_BitGroup(state - entry.base, entry.bits))
            state = entry.state
        BitStreamCodecSupport.write_fixed_width(output, state, _TABLE_LOG)
        for group in reversed(groups):
            BitStreamCodecSupport.write_fixed_width(output, group.value, group.bits)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        if hint is None or hint < 0:
            raise InvalidArgumentError("tANS length hint must be non-negative.")
        if hint == 0:
            return
        present_count = ((input_stream.read_byte() & _BYTE_MASK) << 8) | (input_stream.read_byte() & _BYTE_MASK)
        if present_count < 1 or present_count > 256:
            raise InvalidArgumentError(f"Frequency symbol count out of range. Count: {present_count}")
        frequencies = [0] * 256
        seen = [False] * 256
        for _ in range(present_count):
            symbol = input_stream.read_byte() & _BYTE_MASK
            frequency = ((input_stream.read_byte() & _BYTE_MASK) << 8) | (input_stream.read_byte() & _BYTE_MASK)
            if frequency < 1 or frequency > _TABLE_SIZE:
                raise InvalidArgumentError(f"Frequency out of range for symbol {symbol}: {frequency}")
            if seen[symbol]:
                raise InvalidArgumentError(f"Duplicate symbol in tANS frequency table: {symbol}")
            seen[symbol] = True
            frequencies[symbol] = frequency
        if sum(frequencies) != _TABLE_SIZE:
            raise InvalidArgumentError("Serialized tANS frequency table is invalid.")
        symbol_table = _build_symbol_table(frequencies, self._spread_mode)
        table = _build_decode_table(frequencies, symbol_table)
        initial_state = int(BitStreamCodecSupport.read_fixed_width(input_stream, _TABLE_LOG))
        if initial_state < 0 or initial_state >= _TABLE_SIZE:
            raise InvalidArgumentError("tANS initial state is out of range.")
        state = initial_state
        for _ in range(hint):
            symbol = table.symbol[state]
            output.write_byte(symbol)
            bits = table.bits[state]
            bits_value = int(BitStreamCodecSupport.read_fixed_width(input_stream, bits))
            state = table.base[state] + bits_value
            if state < 0 or state >= _TABLE_SIZE:
                raise InvalidArgumentError("tANS transition state is out of range.")


def _write_frequency_table(output: BitOutputStream, frequencies: List[int], present_symbols: List[int]) -> None:
    output.write_byte((len(present_symbols) >> 8) & _BYTE_MASK)
    output.write_byte(len(present_symbols) & _BYTE_MASK)
    for symbol in present_symbols:
        output.write_byte(symbol & _BYTE_MASK)
        output.write_byte((frequencies[symbol] >> 8) & _BYTE_MASK)
        output.write_byte(frequencies[symbol] & _BYTE_MASK)


def _build_symbol_table(frequencies: List[int], mode: SpreadMode) -> List[int]:
    table = [0] * _TABLE_SIZE
    position = 0
    if mode is SpreadMode.CONTIGUOUS:
        for symbol in range(len(frequencies)):
            for _ in range(frequencies[symbol]):
                table[position] = symbol
                position += 1
        return table
    step = (_TABLE_SIZE >> 1) + (_TABLE_SIZE >> 3) + 3
    for symbol in range(len(frequencies)):
        for _ in range(frequencies[symbol]):
            table[position] = symbol
            position = (position + step) & _TABLE_MASK
    return table


def _build_decode_table(frequencies: List[int], symbol_table: List[int]) -> _DecodeTable:
    next_state = list(frequencies)
    symbols = [0] * _TABLE_SIZE
    bits = [0] * _TABLE_SIZE
    base = [0] * _TABLE_SIZE
    for state in range(_TABLE_SIZE):
        current_symbol = symbol_table[state]
        next_value = next_state[current_symbol]
        next_state[current_symbol] += 1
        if next_value <= 0 or next_value > (_TABLE_SIZE << 1) - 1:
            raise InvalidStateError("Invalid tANS transition construction.")
        bits_count = _TABLE_LOG - (next_value.bit_length() - 1)
        if bits_count < 0 or bits_count > _TABLE_LOG:
            raise InvalidStateError("Invalid tANS bit count.")
        new_base = (next_value << bits_count) - _TABLE_SIZE
        if new_base < 0 or new_base + (1 << bits_count) > _TABLE_SIZE:
            raise InvalidStateError("Invalid tANS decode range.")
        symbols[state] = current_symbol
        bits[state] = bits_count
        base[state] = new_base
    return _DecodeTable(symbols, bits, base)


def _build_encode_table(decode_table: _DecodeTable) -> _EncodeTable:
    entries: List[List[_EncodeEntry]] = [[] for _ in range(256)]
    for state in range(_TABLE_SIZE):
        entries[decode_table.symbol[state]].append(
            _EncodeEntry(decode_table.base[state], decode_table.bits[state], state)
        )
    sorted_entries: List[List[_EncodeEntry]] = []
    for bucket in entries:
        bucket.sort(key=lambda entry: entry.base)
        expected = 0
        for entry in bucket:
            if entry.base != expected:
                raise InvalidStateError("tANS encode ranges do not partition the state table.")
            expected += 1 << entry.bits
        sorted_entries.append(bucket)
    return _EncodeTable(sorted_entries)


def _find_encode_entry(entries: List[_EncodeEntry], state: int) -> _EncodeEntry:
    if not entries:
        raise InvalidArgumentError("Symbol is absent from tANS table.")
    low = 0
    high = len(entries) - 1
    while low <= high:
        middle = (low + high) >> 1
        entry = entries[middle]
        if state < entry.base:
            high = middle - 1
        elif state >= entry.base + (1 << entry.bits):
            low = middle + 1
        else:
            return entry
    raise InvalidArgumentError("tANS encode state is not covered by the symbol table.")


TansSpreadMode = SpreadMode

__all__ = ["SpreadMode", "TansCodec", "TansSpreadMode"]
