"""Fixed-size bit buffer with Pythonic indexing, iteration and slicing."""

from __future__ import annotations

from typing import Iterable, Iterator, List, Union, overload

from dcp.entities.bit.bit import Bit
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError

BitLike = Union[Bit, bool, int]


class BitBuffer:
    """A fixed-size sequence of bits backed by a compact bytearray."""

    def __init__(self, size_in_bits: int) -> None:
        if size_in_bits <= 0:
            raise InvalidArgumentError(f"Size should be >0. Size: {size_in_bits}")
        self._bits = bytearray(size_in_bits)

    @classmethod
    def from_bits(cls, bits: Iterable[BitLike], size_in_bits: int) -> "BitBuffer":
        buffer = cls(size_in_bits)
        for index, bit in enumerate(bits):
            if index >= size_in_bits:
                break
            buffer[index] = bit
        return buffer

    @classmethod
    def from_string(cls, bit_string: str) -> "BitBuffer":
        if not bit_string:
            raise InvalidArgumentError("Size should be >0. Size: 0")
        buffer = cls(len(bit_string))
        for index, char in enumerate(bit_string):
            buffer[index] = Bit.from_char(char)
        return buffer

    def __len__(self) -> int:
        return len(self._bits)

    def __iter__(self) -> Iterator[Bit]:
        return (Bit.TRUE if value else Bit.FALSE for value in self._bits)

    @overload
    def __getitem__(self, index: int) -> Bit: ...

    @overload
    def __getitem__(self, index: slice) -> "BitBuffer": ...

    def __getitem__(self, index: Union[int, slice]) -> Union[Bit, "BitBuffer"]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self._bits))
            selected = self._bits[start:stop:step]
            return self.from_bits(selected, len(selected))
        if index < 0:
            index += len(self._bits)
        if not 0 <= index < len(self._bits):
            raise IndexOutOfBoundsError(f"Index out of bounds. Index: {index}, Size: {len(self._bits)}")
        return Bit.TRUE if self._bits[index] else Bit.FALSE

    def __setitem__(self, index: int, value: BitLike) -> None:
        if index < 0:
            index += len(self._bits)
        if not 0 <= index < len(self._bits):
            raise IndexOutOfBoundsError(f"Index out of bounds. Index: {index}, Size: {len(self._bits)}")
        self._bits[index] = 1 if bool(value) else 0

    def __str__(self) -> str:
        return "".join("1" if value else "0" for value in self._bits)

    def __repr__(self) -> str:
        return f"BitBuffer({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BitBuffer):
            return NotImplemented
        return self._bits == other._bits

    def sub_buffer(self, start_index: int, end_index_exclusive: int | None = None) -> "BitBuffer":
        if end_index_exclusive is None:
            end_index_exclusive = len(self._bits)
        if start_index < 0:
            raise IndexOutOfBoundsError(f"Start Index out of bounds. StartIndex: {start_index}")
        if end_index_exclusive > len(self._bits):
            raise IndexOutOfBoundsError(f"End Index out of bounds. EndIndex: {end_index_exclusive}")
        if start_index > end_index_exclusive:
            raise IndexOutOfBoundsError(f"Start Index out of bounds. StartIndex: {start_index}")
        return self[start_index:end_index_exclusive]

    def append(
        self, bits: Union["BitBuffer", Iterable[BitLike]], append_size_in_bits: int | None = None
    ) -> "BitBuffer":
        append_bits: List[BitLike] = list(bits)
        if append_size_in_bits is None:
            append_size_in_bits = len(append_bits)
        combined = list(self._bits) + [1 if bool(bit) else 0 for bit in append_bits[:append_size_in_bits]]
        if append_size_in_bits > len(append_bits):
            combined.extend([0] * (append_size_in_bits - len(append_bits)))
        return self.from_bits(combined, len(combined))
