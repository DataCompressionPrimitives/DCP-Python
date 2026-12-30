"""String symbol table with dense codes, occurrence statistics and SerDe."""

from __future__ import annotations

from collections.abc import Iterator

from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives import BigUnsignedInteger, UnsignedInteger
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import to_signed_64

_MAXIMUM_COUNT = (1 << 31) - 1
_MAXIMUM_CODE = 0x7FFFFFFF


class SymbolTable(BitStreamSerializable):
    """Map strings to dense numeric codes while tracking occurrence counts."""

    def __init__(self) -> None:
        self._code_by_symbol: dict[str, int] = {}
        self._symbol_by_code: list[str] = []
        self._occurrences: list[int] = []

    def add(self, symbol: str) -> int:
        if symbol is None:
            raise InvalidArgumentError("Symbol must not be null.")
        existing = self._code_by_symbol.get(symbol)
        if existing is None:
            code = len(self._symbol_by_code)
            if code > _MAXIMUM_CODE:
                raise InvalidArgumentError("Symbol table capacity exceeded.")
            self._code_by_symbol[symbol] = code
            self._symbol_by_code.append(symbol)
            self._occurrences.append(0)
        else:
            code = existing
        self._occurrences[code] += 1
        return code

    def get_code(self, symbol: str) -> int | None:
        if symbol is None:
            return None
        return self._code_by_symbol.get(symbol)

    def _validate_code(self, code: int) -> int:
        if code < 0 or code >= len(self._symbol_by_code):
            raise IndexOutOfBoundsError(f"Symbol code out of range: {code}")
        return code

    def get_symbol(self, code: int) -> str:
        return self._symbol_by_code[self._validate_code(code)]

    def get_occurrences(self, code: int) -> int:
        return self._occurrences[self._validate_code(code)]

    @property
    def size(self) -> int:
        return len(self._symbol_by_code)

    @property
    def symbols(self) -> list[str]:
        return list(self._symbol_by_code)

    def __len__(self) -> int:
        return len(self._symbol_by_code)

    def __contains__(self, symbol: object) -> bool:
        return isinstance(symbol, str) and symbol in self._code_by_symbol

    def __iter__(self) -> Iterator[str]:
        return iter(self._symbol_by_code)

    def __getitem__(self, code: int) -> str:
        return self.get_symbol(code)

    @classmethod
    def read_from(cls, bit_input_stream: BitInputStream) -> SymbolTable:
        count = UnsignedInteger.read_from(bit_input_stream, 32).value
        if count < 0 or count > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Symbol count out of range: {count}")
        table = cls()
        for _ in range(count):
            byte_length = UnsignedInteger.read_from(bit_input_stream, 32).value
            if byte_length < 0 or byte_length > _MAXIMUM_COUNT:
                raise InvalidArgumentError(f"Symbol byte length out of range: {byte_length}")
            data = bytes(UnsignedInteger.read_from(bit_input_stream, 8).value for _ in range(byte_length))
            occurrence_value = BigUnsignedInteger.read_from(bit_input_stream, 64).value
            occurrence_count = to_signed_64(occurrence_value)
            symbol = data.decode("utf-8", errors="replace")
            code = table.add(symbol)
            table._occurrences[code] = occurrence_count
        return table

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        UnsignedInteger(len(self._symbol_by_code), 32).write_to(bit_output_stream)
        for code, symbol in enumerate(self._symbol_by_code):
            encoded = symbol.encode("utf-8")
            UnsignedInteger(len(encoded), 32).write_to(bit_output_stream)
            for value in encoded:
                UnsignedInteger(value & 0xFF, 8).write_to(bit_output_stream)
            BigUnsignedInteger(self._occurrences[code], 64).write_to(bit_output_stream)

    def __repr__(self) -> str:
        return f"SymbolTable({self.symbols!r})"


__all__ = ["SymbolTable"]
