"""Unique DNA base symbols built on the DCP symbol multiton."""

from __future__ import annotations

from typing import ClassVar

from dcp.entities.primitives import UnsignedInteger
from dcp.entities.symbol import Symbol, SymbolMultiton
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_KEYS_BY_BASE: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}


class DNASymbol(Symbol):
    """One singleton instance per DNA base, all sharing index value zero."""

    A: ClassVar["DNASymbol"]
    C: ClassVar["DNASymbol"]
    G: ClassVar["DNASymbol"]
    T: ClassVar["DNASymbol"]

    def __init__(self, base: str, key: int) -> None:
        super().__init__(0)
        self._base = base
        self._key = key

    @property
    def base(self) -> str:
        return self._base

    @property
    def key(self) -> int:
        return self._key

    @classmethod
    def alphabet(cls) -> SymbolMultiton[str, DNASymbol]:
        return _SYMBOLS

    @classmethod
    def from_index(cls, index: int) -> DNASymbol:
        return cls.from_key(index)

    @classmethod
    def from_key(cls, key: int) -> DNASymbol:
        if key == 0:
            return cls.A
        if key == 1:
            return cls.C
        if key == 2:
            return cls.G
        if key == 3:
            return cls.T
        raise InvalidArgumentError(f"Unknown DNA symbol key: {key}")

    @classmethod
    def from_base(cls, base: str) -> DNASymbol:
        return _SYMBOLS.intern(base)

    @classmethod
    def read_from(cls, input_stream: BitInputStream) -> DNASymbol:
        key = UnsignedInteger.read_from(input_stream, 2).value
        return cls.from_key(key)

    def write_to(self, output: BitOutputStream) -> None:
        UnsignedInteger(self._key, 2).write_to(output)

    def __str__(self) -> str:
        return self._base

    def __repr__(self) -> str:
        return f"DNASymbol({self._base!r})"


def _create_symbol(base: str) -> DNASymbol:
    key = _KEYS_BY_BASE.get(base)
    if key is None:
        raise InvalidArgumentError(f"Unknown DNA base: {base}")
    return DNASymbol(base, key)


_SYMBOLS: SymbolMultiton[str, DNASymbol] = SymbolMultiton(_create_symbol)
DNASymbol.A = _SYMBOLS.intern("A")
DNASymbol.C = _SYMBOLS.intern("C")
DNASymbol.G = _SYMBOLS.intern("G")
DNASymbol.T = _SYMBOLS.intern("T")

__all__ = ["DNASymbol"]
