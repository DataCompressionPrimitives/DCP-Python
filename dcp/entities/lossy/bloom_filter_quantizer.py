"""Bloom filter membership quantizer with bit-table serialization."""

from __future__ import annotations

from dcp.entities.constants import BITS_IN_AN_INT, MASK_64
from dcp.entities.lossy._codec_support import read_unsigned, write_unsigned
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_HASH_MULTIPLIER = 0xFF51AFD7ED558CCD
_MIX_INCREMENT = 0x9E3779B97F4A7C15
_MAX_SIGNED_INT = (1 << 31) - 1


class BloomFilterQuantizer:
    """Probabilistic membership filter whose bit table round-trips via bit streams."""

    def __init__(self, bit_count: int, hash_count: int) -> None:
        if bit_count < 1:
            raise InvalidArgumentError(f"Bit count must be positive: {bit_count}")
        if hash_count < 1:
            raise InvalidArgumentError(f"Hash count must be positive: {hash_count}")
        self._bit_count = bit_count
        self._hash_count = hash_count
        self._bits = bytearray((bit_count + 7) // 8)

    @property
    def bit_count(self) -> int:
        return self._bit_count

    @property
    def hash_count(self) -> int:
        return self._hash_count

    @property
    def bits(self) -> bytes:
        return bytes(self._bits)

    def add(self, value: int) -> None:
        for hash_iter in range(self._hash_count):
            position = self._position(value, hash_iter)
            self._bits[position >> 3] |= 1 << (position & 7)

    def might_contain(self, value: int) -> bool:
        for hash_iter in range(self._hash_count):
            position = self._position(value, hash_iter)
            if (self._bits[position >> 3] & (1 << (position & 7))) == 0:
                return False
        return True

    def _position(self, value: int, hash_iter: int) -> int:
        mixed = (value + (hash_iter + 1) * _MIX_INCREMENT) & MASK_64
        mixed ^= mixed >> 33
        mixed = (mixed * _HASH_MULTIPLIER) & MASK_64
        mixed ^= mixed >> 33
        return mixed % self._bit_count

    def write_to(self, output: BitOutputStream) -> None:
        write_unsigned(output, self._bit_count, BITS_IN_AN_INT)
        write_unsigned(output, self._hash_count, BITS_IN_AN_INT)
        for bit_index in range(self._bit_count):
            bit_value = (self._bits[bit_index >> 3] & (1 << (bit_index & 7))) != 0
            output.write_bit(bit_value)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> BloomFilterQuantizer:
        bit_count_long = read_unsigned(input_stream, BITS_IN_AN_INT)
        hash_count_long = read_unsigned(input_stream, BITS_IN_AN_INT)
        if bit_count_long <= 0 or bit_count_long > _MAX_SIGNED_INT:
            raise InvalidArgumentError(f"Invalid Bloom filter bit count: {bit_count_long}")
        if hash_count_long <= 0 or hash_count_long > _MAX_SIGNED_INT:
            raise InvalidArgumentError(f"Invalid Bloom filter hash count: {hash_count_long}")
        decoded = BloomFilterQuantizer(bit_count_long, hash_count_long)
        for bit_index in range(bit_count_long):
            if input_stream.read_bit():
                decoded._bits[bit_index >> 3] |= 1 << (bit_index & 7)
        return decoded
