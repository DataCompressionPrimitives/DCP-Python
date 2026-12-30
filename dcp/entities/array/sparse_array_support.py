"""Shared sorted sparse-entry serialization helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar

from dcp.entities.array._support import read_like
from dcp.entities.bit import BitStreamSerializable
from dcp.entities.primitives import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

T = TypeVar("T", bound=BitStreamSerializable)
_MAXIMUM_COUNT = (1 << 31) - 1


class SparseArraySupport:
    """Sorted sparse-entry framing shared by indexed and bounded sparse arrays."""

    def __new__(cls) -> SparseArraySupport:
        raise TypeError("SparseArraySupport is a utility class.")

    @staticmethod
    def write_entries(
        output: BitOutputStream,
        entries: Mapping[int, T],
    ) -> None:
        if entries is None:
            raise InvalidArgumentError("Entries must not be null.")
        UnsignedInteger(len(entries), 32).write_to(output)
        for index in sorted(entries):
            UnsignedInteger(index, 32).write_to(output)
            entries[index].write_to(output)

    @staticmethod
    def read_entries(
        input_stream: BitInputStream,
        prototype: T,
        maximum_index_exclusive: int,
    ) -> dict[int, T]:
        count = UnsignedInteger.read_from(input_stream, 32).value
        if count < 0 or count > _MAXIMUM_COUNT:
            raise InvalidArgumentError(f"Sparse count out of range: {count}")
        entries: dict[int, T] = {}
        for _ in range(count):
            index = UnsignedInteger.read_from(input_stream, 32).value
            if index < 0 or index >= maximum_index_exclusive:
                raise InvalidArgumentError(f"Sparse index out of range: {index}")
            entries[index] = read_like(prototype, input_stream)
        return {index: entries[index] for index in sorted(entries)}


__all__ = ["SparseArraySupport"]
