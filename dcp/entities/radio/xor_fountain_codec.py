"""Systematic LT-style XOR fountain codec with Gaussian-elimination decoding."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import overload

from dcp.entities.bit import BitStreamCodec
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import GAMMA, bounded_int, mix, to_unsigned_64, unit_double

_DEGREE_ONE_THRESHOLD = 0.20
_DEGREE_TWO_THRESHOLD = 0.50
_DEGREE_THREE_THRESHOLD = 0.75
_MAXIMUM_RANDOM_DEGREE = 8
_DEGREE_ONE = 1
_DEGREE_TWO = 2
_DEGREE_THREE = 3
_DEGREE_FOUR = 4
_SEED_MASK = 0x7FFFFFFF
_SEED_SHIFT = 33
_SEED_MIX_MASK = 0xFFFFFFFF
_INT32_MAX = 0x7FFFFFFF


def _write_unsigned_field(output: BitOutputStream, value: int, size_in_bits: int) -> None:
    maximum = (1 << size_in_bits) - 1
    if value < 0 or value > maximum:
        raise InvalidArgumentError(f"Value cannot be greater than Maximum: {maximum}. Value: {value}")
    for bit_index in range(size_in_bits - 1, -1, -1):
        output.write_bit((value >> bit_index) & 1)


def _read_unsigned_field(input_stream: BitInputStream, size_in_bits: int) -> int:
    value = 0
    for _ in range(size_in_bits):
        value = (value << 1) | int(input_stream.read_bit())
    return value


class Symbol:
    """Immutable fountain symbol: seed and XOR payload."""

    __slots__ = ("_seed", "_data")

    def __init__(self, seed: int, data: bytes) -> None:
        if data is None:
            raise InvalidArgumentError("Symbol data must not be null.")
        self._seed = seed
        self._data = bytes(data)

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def data(self) -> bytes:
        return self._data

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Symbol):
            return NotImplemented
        return self._seed == other._seed and self._data == other._data

    def __repr__(self) -> str:
        return f"Symbol(seed={self._seed!r}, data={self._data!r})"


class Decoder:
    """Incremental Gaussian-elimination decoder for XOR fountain symbols."""

    def __init__(self, block_count: int, block_size: int) -> None:
        if block_count <= 0:
            raise InvalidArgumentError("Block count must be positive.")
        if block_size <= 0:
            raise InvalidArgumentError("Block size must be positive.")
        self._block_count = block_count
        self._block_size = block_size
        self._pivot_present = [False] * block_count
        self._pivot_coefficients = [[False] * block_count for _ in range(block_count)]
        self._pivot_data = [bytearray(block_size) for _ in range(block_count)]
        self._rank = 0

    @property
    def block_count(self) -> int:
        return self._block_count

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def is_complete(self) -> bool:
        return self._rank == self._block_count

    def add_symbol(self, symbol: Symbol) -> bool:
        if symbol is None:
            raise InvalidArgumentError("Symbol must not be null.")
        data = bytearray(symbol.data)
        if len(data) != self._block_size:
            raise InvalidArgumentError("Symbol size does not match block size.")
        coefficients = XorFountainCodec.subset_for_symbol(self._block_count, symbol.seed)
        column = Decoder._next_set_bit(coefficients, 0)
        while column >= 0:
            if not self._pivot_present[column]:
                self._pivot_coefficients[column] = coefficients
                self._pivot_data[column] = data
                self._pivot_present[column] = True
                self._rank += 1
                return True
            Decoder._xor_bools(coefficients, self._pivot_coefficients[column])
            Decoder._xor_bytes(data, self._pivot_data[column])
            column = Decoder._next_set_bit(coefficients, column + 1)
        if not Decoder._is_zero(data):
            raise InvalidArgumentError("Inconsistent fountain symbols.")
        return False

    def decode_partial(self) -> list[bytes | None]:
        """Reconstruct all currently solvable blocks; others are ``None``."""

        blocks: list[bytes | None] = [None] * self._block_count
        for column in range(self._block_count - 1, -1, -1):
            if not self._pivot_present[column]:
                continue
            data = bytearray(self._pivot_data[column])
            solvable = True
            for other in range(column + 1, self._block_count):
                if self._pivot_coefficients[column][other]:
                    other_block = blocks[other]
                    if other_block is None:
                        solvable = False
                        break
                    Decoder._xor_bytes(data, other_block)
            if solvable:
                blocks[column] = bytes(data)
        return blocks

    def _decode_blocks(self) -> list[bytes]:
        if not self.is_complete:
            raise InvalidStateError("Not enough independent fountain symbols.")
        blocks = self.decode_partial()
        result: list[bytes] = []
        for block in blocks:
            if block is None:
                raise InvalidStateError("Not enough independent fountain symbols.")
            result.append(block)
        return result

    @overload
    def decode(self) -> list[bytes]: ...

    @overload
    def decode(self, original_length: int) -> bytes: ...

    def decode(self, original_length: int | None = None) -> list[bytes] | bytes:
        if original_length is None:
            return self._decode_blocks()
        if original_length < 0 or original_length > self._block_count * self._block_size:
            raise InvalidArgumentError("Original length is out of range.")
        blocks = self._decode_blocks()
        return b"".join(blocks)[:original_length]

    def decode_with_length(self, original_length: int) -> bytes:
        return self.decode(original_length)

    @staticmethod
    def _next_set_bit(coefficients: Sequence[bool], start: int) -> int:
        for column in range(start, len(coefficients)):
            if coefficients[column]:
                return column
        return -1

    @staticmethod
    def _xor_bools(target: list[bool], source: Sequence[bool]) -> None:
        for index in range(len(target)):
            target[index] ^= source[index]

    @staticmethod
    def _xor_bytes(target: bytearray, source: bytes | bytearray) -> None:
        for index in range(len(target)):
            target[index] ^= source[index]

    @staticmethod
    def _is_zero(data: bytes | bytearray) -> bool:
        return all(value == 0 for value in data)


@dataclass(frozen=True)
class Hint:
    """Immutable stream codec hint validated at construction."""

    block_size: int
    original_length: int
    symbol_count: int
    seed: int
    block_count: int = field(init=False)

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise InvalidArgumentError("Block size must be positive.")
        if self.original_length <= 0:
            raise InvalidArgumentError("Original length must be positive.")
        blocks = XorFountainCodec._compute_block_count(self.original_length, self.block_size)
        if self.symbol_count < blocks:
            raise InvalidArgumentError("Need at least one symbol per source block.")
        object.__setattr__(self, "block_count", blocks)


class StreamCodec(BitStreamCodec[Hint]):
    """Streaming adapter for fountain symbols parameterized by :class:`Hint`."""

    MAGIC = b"DCPFOUNT"
    VERSION = 1

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: Hint) -> None:
        if output is None or input is None or hint is None:
            raise InvalidArgumentError("Output, input and hint must not be null.")
        data = input.read_bytes(hint.original_length)
        symbols = XorFountainCodec.encode(data, hint.block_size, hint.symbol_count, hint.seed)
        output.write_bytes(self.MAGIC)
        _write_unsigned_field(output, self.VERSION, 8)
        for symbol in symbols:
            _write_unsigned_field(output, symbol.seed, 32)
            output.write_bytes(symbol.data)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: Hint) -> None:
        if input is None or output is None or hint is None:
            raise InvalidArgumentError("Input, output and hint must not be null.")
        magic = input.read_bytes(len(self.MAGIC))
        if magic != self.MAGIC:
            raise InvalidArgumentError("Invalid fountain stream magic.")
        version = _read_unsigned_field(input, 8)
        if version != self.VERSION:
            raise InvalidArgumentError(f"Unsupported fountain stream version: {version}")
        decoder = Decoder(hint.block_count, hint.block_size)
        for _ in range(hint.symbol_count):
            seed = _read_unsigned_field(input, 32)
            payload = input.read_bytes(hint.block_size)
            decoder.add_symbol(Symbol(seed, payload))
        decoded = decoder.decode(hint.original_length)
        output.write_bytes(decoded)


class XorFountainCodec:
    """Systematic LT-style XOR fountain codec."""

    @staticmethod
    def _compute_block_count(original_length: int, block_size: int) -> int:
        return (original_length + block_size - 1) // block_size

    @staticmethod
    def encode(data: bytes, block_size: int, symbol_count: int, seed: int) -> list[Symbol]:
        """Split data into blocks and emit systematic plus LT XOR symbols."""

        if data is None or len(data) == 0:
            raise InvalidArgumentError("Data must not be null or empty.")
        if block_size <= 0:
            raise InvalidArgumentError("Block size must be positive.")
        raw = bytes(data)
        block_count = XorFountainCodec._compute_block_count(len(raw), block_size)
        if symbol_count < block_count:
            raise InvalidArgumentError("Need at least one symbol per source block.")
        blocks = [bytearray(block_size) for _ in range(block_count)]
        for block in range(block_count):
            offset = block * block_size
            length = min(block_size, len(raw) - offset)
            blocks[block][:length] = raw[offset : offset + length]
        symbols: list[Symbol] = []
        for index in range(symbol_count):
            if index < block_count:
                symbol_seed = index
            else:
                symbol_seed = XorFountainCodec._random_seed(block_count, seed, index)
            coefficients = XorFountainCodec.subset_for_symbol(block_count, symbol_seed)
            payload = bytearray(block_size)
            for block in range(block_count):
                if coefficients[block]:
                    Decoder._xor_bytes(payload, blocks[block])
            symbols.append(Symbol(symbol_seed, bytes(payload)))
        return symbols

    @staticmethod
    def subset_for_symbol(block_count: int, symbol_seed: int) -> list[bool]:
        """Return the block-selection mask for a symbol seed."""

        if block_count <= 0:
            raise InvalidArgumentError("Block count must be positive.")
        if 0 <= symbol_seed < block_count:
            systematic = [False] * block_count
            systematic[symbol_seed] = True
            return systematic
        state = mix((symbol_seed & _SEED_MIX_MASK) ^ GAMMA)
        indices = list(range(block_count))
        selector = unit_double(state)
        state = mix(state + 1)
        if selector < _DEGREE_ONE_THRESHOLD:
            degree = _DEGREE_ONE
        elif selector < _DEGREE_TWO_THRESHOLD:
            degree = _DEGREE_TWO
        elif selector < _DEGREE_THREE_THRESHOLD:
            degree = _DEGREE_THREE
        else:
            maximum = min(block_count, _MAXIMUM_RANDOM_DEGREE)
            extra = bounded_int(state, maximum - _DEGREE_THREE) if maximum > _DEGREE_FOUR else 0
            degree = _DEGREE_FOUR + extra
        degree = max(_DEGREE_ONE, min(degree, block_count))
        for selected in range(degree):
            remaining = block_count - selected
            swap = selected + bounded_int(mix(state + selected + 1), remaining)
            indices[selected], indices[swap] = indices[swap], indices[selected]
        result = [False] * block_count
        for selected in range(degree):
            result[indices[selected]] = True
        return result

    @staticmethod
    def _random_seed(block_count: int, seed: int, index: int) -> int:
        mixed = mix(seed + index * GAMMA)
        candidate = (to_unsigned_64(mixed) >> _SEED_SHIFT) & _SEED_MASK
        value_range = _INT32_MAX - block_count
        if value_range <= 0:
            return max(block_count, candidate)
        return block_count + (candidate % value_range)


XorFountainCodec.Symbol = Symbol  # type: ignore[attr-defined]
XorFountainCodec.Decoder = Decoder  # type: ignore[attr-defined]
XorFountainCodec.Hint = Hint  # type: ignore[attr-defined]
XorFountainCodec.StreamCodec = StreamCodec  # type: ignore[attr-defined]
