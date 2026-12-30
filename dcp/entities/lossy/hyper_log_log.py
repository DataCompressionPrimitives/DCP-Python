"""HyperLogLog cardinality estimator with register serialization."""

from __future__ import annotations

import math

from dcp.entities.constants import BITS_IN_A_SHORT, MASK_64
from dcp.entities.lossy._codec_support import read_unsigned, write_unsigned
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MIX_CONSTANT_1 = 0xFF51AFD7ED558CCD
_MIX_CONSTANT_2 = 0xC4CEB9FE1A85EC53


class HyperLogLog:
    """HyperLogLog estimator over a 64-bit hashed value stream."""

    def __init__(self, precision: int) -> None:
        if precision < 4 or precision > 16:
            raise InvalidArgumentError(f"Precision must be in range 4-16: {precision}")
        self._precision = precision
        self._registers = bytearray(1 << precision)

    @property
    def precision(self) -> int:
        return self._precision

    @property
    def registers(self) -> bytes:
        return bytes(self._registers)

    def add(self, value: int) -> None:
        hashed = self._mix64(value)
        index = hashed >> (64 - self._precision)
        remaining = (hashed << self._precision) & MASK_64
        if remaining == 0:
            leading_zeros = 64 - self._precision + 1
        else:
            leading_zeros = (64 - remaining.bit_length()) + 1
        if leading_zeros > self._registers[index]:
            self._registers[index] = min(255, leading_zeros)

    def estimate(self) -> float:
        register_count = len(self._registers)
        if register_count == 16:
            alpha = 0.673
        elif register_count == 32:
            alpha = 0.697
        elif register_count == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1.0 + 1.079 / register_count)
        total = 0.0
        zero_count = 0
        for register in self._registers:
            value = register & 0xFF
            shift = value & 63
            divisor = 1 << shift
            if divisor >= (1 << 63):
                divisor -= 1 << 64
            total += 1.0 / divisor
            if value == 0:
                zero_count += 1
        estimate = alpha * register_count * register_count / total
        if estimate <= 2.5 * register_count and zero_count > 0:
            estimate = register_count * math.log(register_count / zero_count)
        return estimate

    def write_to(self, output: BitOutputStream) -> None:
        write_unsigned(output, self._precision, BITS_IN_A_SHORT)
        output.write_bytes(self._registers)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> HyperLogLog:
        precision = read_unsigned(input_stream, BITS_IN_A_SHORT)
        decoded = HyperLogLog(precision)
        decoded._registers = bytearray(input_stream.read_bytes(len(decoded._registers)))
        return decoded

    @staticmethod
    def _mix64(value: int) -> int:
        mixed = value & MASK_64
        mixed ^= mixed >> 33
        mixed = (mixed * _MIX_CONSTANT_1) & MASK_64
        mixed ^= mixed >> 33
        mixed = (mixed * _MIX_CONSTANT_2) & MASK_64
        mixed ^= mixed >> 33
        return mixed
