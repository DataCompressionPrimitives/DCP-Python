"""Canonical Huffman sequence codec for unique symbols."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Sequence
from typing import Generic, Protocol, TypeVar, cast

from dcp.entities.constants import (
    BITS_IN_A_SHORT,
    BITS_IN_AN_INT,
)
from dcp.entities.primitives import UnsignedInteger
from dcp.entities.symbol.symbol import Symbol
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

T = TypeVar("T", bound=Symbol)
_MAXIMUM_COUNT = (1 << 31) - 1


class _HuffmanTable(Protocol):
    def write_symbol(self, output: BitOutputStream, symbol: int) -> None: ...

    def read_symbol(self, input_stream: BitInputStream) -> int: ...


class _CanonicalHuffmanClass(Protocol):
    MAXIMUM_CODE_BITS: int

    @classmethod
    def build(
        cls,
        symbols: Sequence[int],
        weights: Sequence[int],
        maximum_code_bits: int,
    ) -> _HuffmanTable: ...

    @classmethod
    def from_code_lengths(
        cls,
        symbols: Sequence[int],
        lengths: Sequence[int],
    ) -> _HuffmanTable: ...


def _load_canonical_huffman() -> type[_CanonicalHuffmanClass]:
    module_names = (
        "dcp.entities.codes",
        "dcp.entities.codes.statistical",
        "dcp.entities.codes.statistical.canonical_huffman",
    )
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        huffman = getattr(module, "CanonicalHuffman", None)
        if huffman is not None:
            return cast(type[_CanonicalHuffmanClass], huffman)
    raise ImportError("dcp.entities.codes.CanonicalHuffman is not available.")


def _table_symbol_count(table: _HuffmanTable) -> int:
    raw: object = getattr(table, "symbol_count")
    if callable(raw):
        raw = cast(Callable[[], object], raw)()
    if not isinstance(raw, int):
        raise InvalidArgumentError("Canonical Huffman table has invalid symbol count.")
    return raw


def _table_indexed_value(table: _HuffmanTable, name: str, index: int) -> int:
    raw_method: object = getattr(table, name)
    if not callable(raw_method):
        raise InvalidArgumentError(f"Canonical Huffman table must define {name}.")
    raw: object = cast(Callable[[int], object], raw_method)(index)
    if not isinstance(raw, int):
        raise InvalidArgumentError(f"Canonical Huffman table {name} returned a non-integer.")
    return raw


def _to_signed_32(value: int) -> int:
    masked = value & 0xFFFFFFFF
    return masked - (1 << 32) if masked >= (1 << 31) else masked


def _default_symbol_key(symbol: T) -> int:
    return symbol.key


class SymbolSequenceCodec(Generic[T]):
    """Canonical Huffman codec for sequences of unique symbols."""

    def __init__(
        self,
        symbol_factory: Callable[[int], T],
        symbol_key: Callable[[T], int] | None = None,
    ) -> None:
        if symbol_factory is None:
            raise InvalidArgumentError("Symbol factory and key must not be null.")
        self._symbol_factory = symbol_factory
        self._symbol_key: Callable[[T], int] = _default_symbol_key if symbol_key is None else symbol_key

    def write_to(self, output: BitOutputStream, symbols: Iterable[T]) -> None:
        if symbols is None:
            raise InvalidArgumentError("Symbol sequence must not be null.")
        sequence = list(symbols)
        frequencies: dict[int, int] = {}
        for symbol in sequence:
            if symbol is None:
                raise InvalidArgumentError("Symbol sequence must not contain null.")
            key = self._symbol_key(symbol)
            frequencies[key] = frequencies.get(key, 0) + 1
        symbol_count = len(sequence)
        if symbol_count > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Symbol count out of range: {symbol_count}")
        UnsignedInteger(symbol_count, BITS_IN_AN_INT).write_to(output)
        if symbol_count == 0:
            return

        ordered = sorted(frequencies.items())
        symbols_by_key = [entry[0] for entry in ordered]
        weights = [entry[1] for entry in ordered]
        huffman_class = _load_canonical_huffman()
        table = huffman_class.build(
            symbols_by_key,
            weights,
            huffman_class.MAXIMUM_CODE_BITS,
        )
        table_symbol_count = _table_symbol_count(table)
        UnsignedInteger(table_symbol_count, BITS_IN_AN_INT).write_to(output)
        for entry in range(table_symbol_count):
            symbol_at = _table_indexed_value(table, "symbol_at", entry)
            UnsignedInteger(symbol_at & 0xFFFFFFFF, BITS_IN_AN_INT).write_to(output)
            length_at = _table_indexed_value(table, "length_at", entry)
            UnsignedInteger(length_at, BITS_IN_A_SHORT).write_to(output)
        for symbol in sequence:
            table.write_symbol(output, self._symbol_key(symbol))

    def read_from(self, input_stream: BitInputStream) -> list[T]:
        symbol_count_long = UnsignedInteger.read_from(input_stream, BITS_IN_AN_INT).value
        if symbol_count_long < 0 or symbol_count_long > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Symbol count out of range: {symbol_count_long}")
        symbol_count = symbol_count_long
        result: list[T] = []
        if symbol_count == 0:
            return result

        alphabet_size_long = UnsignedInteger.read_from(input_stream, BITS_IN_AN_INT).value
        if alphabet_size_long < 1 or alphabet_size_long > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Symbol alphabet size out of range: {alphabet_size_long}")
        alphabet_size = alphabet_size_long
        symbols_by_key: list[int] = []
        lengths: list[int] = []
        for _ in range(alphabet_size):
            symbols_by_key.append(_to_signed_32(UnsignedInteger.read_from(input_stream, BITS_IN_AN_INT).value))
            lengths.append(UnsignedInteger.read_from(input_stream, BITS_IN_A_SHORT).value)
        huffman_class = _load_canonical_huffman()
        table = huffman_class.from_code_lengths(symbols_by_key, lengths)
        for _ in range(symbol_count):
            key = table.read_symbol(input_stream)
            symbol = self._symbol_factory(key)
            if symbol is None:
                raise InvalidArgumentError(f"Symbol factory returned null for key: {key}")
            result.append(symbol)
        return result


__all__ = ["SymbolSequenceCodec"]
