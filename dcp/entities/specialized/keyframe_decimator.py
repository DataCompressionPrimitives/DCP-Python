"""Error-bounded keyframe decimation for scalar or vector animation samples."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


def select_keyframes(
    times: Sequence[float] | None,
    values: Sequence[Sequence[float]] | None,
    max_error: float,
) -> list[int]:
    """Select keyframe indices that keep every intermediate sample within ``max_error``."""

    _validate(times, values, max_error)
    assert times is not None and values is not None
    if len(times) == 0:
        return []
    kept = [0]
    anchor = 0
    while anchor < len(times) - 1:
        farthest = anchor + 1
        for candidate in range(anchor + 2, len(times)):
            if _within_error(times, values, anchor, candidate, max_error):
                farthest = candidate
            else:
                break
        kept.append(farthest)
        anchor = farthest
    return kept


def reconstruct(
    times: Sequence[float] | None,
    values: Sequence[Sequence[float]] | None,
    keyframes: Sequence[int] | None,
) -> list[list[float]]:
    """Linearly reconstruct every sample from the selected keyframes."""

    if times is None or values is None or keyframes is None:
        raise InvalidArgumentError("Times, values and keyframes must not be null.")
    _validate(times, values, 0.0)
    if len(keyframes) == 0:
        if len(times) != 0:
            raise InvalidArgumentError("Keyframes must not be empty.")
        return []
    for index, keyframe in enumerate(keyframes):
        if keyframe < 0 or keyframe >= len(times) or (index > 0 and keyframe <= keyframes[index - 1]):
            raise InvalidArgumentError("Keyframe indices must be increasing and valid.")
    result: list[list[float]] = []
    segment = 0
    for sample in range(len(times)):
        while segment + 2 < len(keyframes) and keyframes[segment + 1] < sample:
            segment += 1
        left = keyframes[segment]
        right = keyframes[min(segment + 1, len(keyframes) - 1)]
        if left == right or sample == left:
            result.append(list(values[left]))
        elif sample == right:
            result.append(list(values[right]))
        else:
            alpha = (times[sample] - times[left]) / (times[right] - times[left])
            result.append(
                [
                    values[left][dimension] + alpha * (values[right][dimension] - values[left][dimension])
                    for dimension in range(len(values[left]))
                ]
            )
    return result


def _within_error(
    times: Sequence[float],
    values: Sequence[Sequence[float]],
    left: int,
    right: int,
    max_error: float,
) -> bool:
    duration = times[right] - times[left]
    for sample in range(left + 1, right):
        alpha = (times[sample] - times[left]) / duration
        squared = 0.0
        for dimension in range(len(values[left])):
            interpolated = values[left][dimension] + alpha * (values[right][dimension] - values[left][dimension])
            error = values[sample][dimension] - interpolated
            squared += error * error
        if math.sqrt(squared) > max_error:
            return False
    return True


def _validate(
    times: Sequence[float] | None,
    values: Sequence[Sequence[float]] | None,
    max_error: float,
) -> None:
    if times is None or values is None:
        raise InvalidArgumentError("Times and values must not be null.")
    if len(times) != len(values):
        raise InvalidArgumentError("Times and values must have equal lengths.")
    if not math.isfinite(max_error) or max_error < 0.0:
        raise InvalidArgumentError("Max error must be non-negative and finite.")
    if len(values) == 0:
        return
    if values[0] is None:
        raise InvalidArgumentError("Value rows must not be null.")
    dimensions = len(values[0])
    for index in range(len(times)):
        if index > 0 and not (times[index] > times[index - 1]):
            raise InvalidArgumentError("Times must be strictly increasing.")
        if values[index] is None or len(values[index]) != dimensions:
            raise InvalidArgumentError("Value rows must have equal dimensions.")


__all__ = ["reconstruct", "select_keyframes"]
