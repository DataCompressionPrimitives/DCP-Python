"""Periodic-wave reduction averaging each residue class modulo a period."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_doubles,
    read_int,
    write_doubles,
    write_int,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class PeriodicWaveTransformer:
    """Average each residue class modulo ``period`` and repeat the pattern."""

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], period: int) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if period < 1 or period > 65536:
            raise InvalidArgumentError(f"Period must be 1-65536: {period}")
        sums = [0.0] * period
        counts = [0] * period
        for index, value in enumerate(values):
            residue = index % period
            sums[residue] += value
            counts[residue] += 1
        pattern = [0.0 if counts[residue] == 0 else sums[residue] / counts[residue] for residue in range(period)]
        write_int(output, len(values))
        write_int(output, period)
        write_doubles(output, pattern)

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        length = read_int(input_stream)
        period = read_int(input_stream)
        pattern = read_doubles(input_stream)
        if length < 0 or period < 1 or len(pattern) != period:
            raise InvalidArgumentError("Invalid periodic wave header.")
        return [pattern[index % period] for index in range(length)]
