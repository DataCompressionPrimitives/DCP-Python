"""Bins shape sizes or scalar measurements into fixed-width histogram bins."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


def bin_values(
    values: Sequence[int] | None,
    minimum: int,
    maximum: int,
    bin_count: int,
) -> list[int]:
    """Return a ``bin_count``-bucket histogram of clamped values."""

    if values is None:
        raise InvalidArgumentError("Values must not be null.")
    if bin_count < 1:
        raise InvalidArgumentError(f"Bin count must be >= 1: {bin_count}")
    if maximum < minimum:
        raise InvalidArgumentError("Maximum must be >= minimum.")
    value_range = maximum - minimum + 1
    histogram = [0] * bin_count
    for value in values:
        clamped = max(minimum, min(maximum, value))
        bin_index = ((clamped - minimum) * bin_count) // value_range
        if bin_index >= bin_count:
            bin_index = bin_count - 1
        histogram[bin_index] += 1
    return histogram


bin = bin_values

__all__ = ["bin", "bin_values"]
