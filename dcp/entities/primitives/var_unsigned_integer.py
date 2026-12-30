"""Variable-width unsigned integer using continuation buckets."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.entities.constants import BITS_IN_A_BYTE
from dcp.entities.primitives.unsigned_integer import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class VarUnsignedInteger(BitStreamSerializable):
    """An unsigned integer split into fixed-size chunks with a continuation bit."""

    __slots__ = ("_chunk_size_in_bits", "_chunk_value_bits", "_size_in_bits", "_value")

    def __init__(self, value: UnsignedInteger, chunk_size_in_bits: int) -> None:
        absolute_min_size_in_bits = 2
        if chunk_size_in_bits < absolute_min_size_in_bits:
            raise InvalidArgumentError(
                f"Given ChunkSize is Lesser than Absolute Minimum: {absolute_min_size_in_bits}. "
                f"ChunkSize: {chunk_size_in_bits}"
            )
        optimum_size_in_bits = BITS_IN_A_BYTE
        if chunk_size_in_bits < optimum_size_in_bits:
            raise InvalidArgumentError(
                f"Given ChunkSize is Lesser than Optimum: {optimum_size_in_bits}. "
                f"Consider Fixed Length. ChunkSize: {chunk_size_in_bits}"
            )
        self._size_in_bits = value.size_in_bits
        if chunk_size_in_bits == self._size_in_bits:
            raise InvalidArgumentError(
                f"Given ChunkSize is Equal to ValueSize: {self._size_in_bits}. Consider Fixed Length."
            )
        if chunk_size_in_bits > self._size_in_bits:
            raise InvalidArgumentError(
                f"Given ChunkSize is Greater Size: {self._size_in_bits}. ChunkSize: {chunk_size_in_bits}"
            )
        self._value = value
        self._chunk_size_in_bits = chunk_size_in_bits
        self._chunk_value_bits = chunk_size_in_bits - 1

    @property
    def value(self) -> int:
        return self._value.value

    @property
    def unsigned_integer(self) -> UnsignedInteger:
        return self._value

    @property
    def size_in_bits(self) -> int:
        return self._size_in_bits

    @property
    def chunk_size_in_bits(self) -> int:
        return self._chunk_size_in_bits

    @property
    def chunk_value_bits(self) -> int:
        return self._chunk_value_bits

    @classmethod
    def read_from(
        cls,
        bit_input_stream: BitInputStream,
        size_in_bits: int,
        chunk_size_in_bits: int,
    ) -> VarUnsignedInteger:
        template = cls(UnsignedInteger(0, size_in_bits), chunk_size_in_bits)
        return template._read_from(bit_input_stream)

    def _read_from(self, bit_input_stream: BitInputStream) -> VarUnsignedInteger:
        size_in_bits = self._size_in_bits
        chunk_value_bits = self._chunk_value_bits
        number_of_chunks = size_in_bits // chunk_value_bits
        left_over_bits = size_in_bits % chunk_value_bits
        padded_bits = 0 if left_over_bits == 0 else chunk_value_bits - left_over_bits
        total_number_of_chunks = number_of_chunks + (1 if padded_bits > 0 else 0)

        total_bits: list[Bit] = []
        read_bits = 0
        for chunk_index in range(total_number_of_chunks):
            chunk_iter = total_number_of_chunks - 1 - chunk_index
            sentinel_bit = bit_input_stream.read_bit()
            if chunk_iter == 0 and bool(sentinel_bit):
                raise InvalidArgumentError(
                    f"Did not get End Sentinel in TotalChunks: {total_number_of_chunks}. Size: {size_in_bits}"
                )
            chunk_bits = bit_input_stream.read_bits(chunk_value_bits)
            total_bits.extend(chunk_bits)
            read_bits += chunk_value_bits
            if not bool(sentinel_bit):
                break

        if size_in_bits == read_bits:
            read_integer_bits = total_bits[:read_bits]
        elif read_bits < size_in_bits:
            bits_to_pad_left = size_in_bits - read_bits
            read_integer_bits = [Bit.FALSE] * bits_to_pad_left + total_bits[:read_bits]
        else:
            bits_to_unpad = read_bits - size_in_bits
            read_integer_bits = total_bits[bits_to_unpad:read_bits]

        unsigned_integer = UnsignedInteger.from_bits(read_integer_bits, size_in_bits)
        return VarUnsignedInteger(unsigned_integer, self._chunk_size_in_bits)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        size_in_bits = self._size_in_bits
        chunk_value_bits = self._chunk_value_bits
        number_of_chunks = size_in_bits // chunk_value_bits
        left_over_bits = size_in_bits % chunk_value_bits
        padded_bits = 0 if left_over_bits == 0 else chunk_value_bits - left_over_bits
        total_number_of_chunks = number_of_chunks + (1 if padded_bits > 0 else 0)

        value_bits = list(self._value)
        if padded_bits > 0:
            total_bits = [Bit.FALSE] * padded_bits + value_bits
        else:
            total_bits = value_bits

        for current_chunk in range(total_number_of_chunks):
            next_chunk = current_chunk + 1
            start_index = current_chunk * chunk_value_bits
            end_index = next_chunk * chunk_value_bits
            bit_output_stream.write_bit(Bit.TRUE if next_chunk < total_number_of_chunks else Bit.FALSE)
            bit_output_stream.write_bits(total_bits[start_index:end_index])

    def __eq__(self, other: object) -> bool:
        if isinstance(other, VarUnsignedInteger):
            return self.value == other.value
        if isinstance(other, bool):
            return False
        if isinstance(other, int):
            return self.value == other
        if isinstance(other, float):
            try:
                return self.value == int(other)
            except (ValueError, OverflowError):
                return False
        return False

    def __hash__(self) -> int:
        return hash(self.value)

    def __int__(self) -> int:
        return self.value

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return f"VarUnsignedInteger(UnsignedInteger({self.value}, {self._size_in_bits}), {self._chunk_size_in_bits})"


__all__ = ["VarUnsignedInteger"]
