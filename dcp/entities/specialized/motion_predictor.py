"""Block translation motion predictor for 8-bit frames."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike

_LONG_MAX = (1 << 63) - 1


def _validate_frame(frame: BytesLike | None, width: int, height: int) -> None:
    if frame is None or width <= 0 or height <= 0 or len(frame) != width * height:
        raise InvalidArgumentError("Invalid frame dimensions or length.")


def _validate_frames(first: BytesLike | None, second: BytesLike | None, width: int, height: int) -> None:
    _validate_frame(first, width, height)
    _validate_frame(second, width, height)


def find_best_translation(
    previous: BytesLike | None,
    current: BytesLike | None,
    width: int,
    height: int,
    search_radius: int,
) -> tuple[int, int]:
    """Return the best ``(dx, dy)`` translation minimizing clipped-frame SAD."""

    _validate_frames(previous, current, width, height)
    if search_radius < 0:
        raise InvalidArgumentError(f"Search radius cannot be negative: {search_radius}")
    assert previous is not None and current is not None
    prev = bytes(previous)
    curr = bytes(current)
    best_dx = 0
    best_dy = 0
    best_sad = _LONG_MAX
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            sad = 0
            compared = 0
            for y in range(height):
                source_y = y - dy
                if source_y < 0 or source_y >= height:
                    continue
                current_row = y * width
                previous_row = source_y * width
                for x in range(width):
                    source_x = x - dx
                    if source_x < 0 or source_x >= width:
                        continue
                    sad += abs(curr[current_row + x] - prev[previous_row + source_x])
                    compared += 1
            if compared > 0 and sad < best_sad:
                best_sad = sad
                best_dx = dx
                best_dy = dy
    return best_dx, best_dy


def predict(
    previous: BytesLike | None,
    width: int,
    height: int,
    dx: int,
    dy: int,
) -> bytes:
    """Return a translated prediction frame; uncovered pixels are zero."""

    _validate_frame(previous, width, height)
    assert previous is not None
    prev = bytes(previous)
    prediction = bytearray(width * height)
    for y in range(height):
        source_y = y - dy
        if source_y < 0 or source_y >= height:
            continue
        for x in range(width):
            source_x = x - dx
            if source_x < 0 or source_x >= width:
                continue
            prediction[y * width + x] = prev[source_y * width + source_x]
    return bytes(prediction)


def residual(
    previous: BytesLike | None,
    current: BytesLike | None,
    width: int,
    height: int,
    dx: int,
    dy: int,
) -> bytes:
    """Return the modulo-256 residual between ``current`` and the translated prediction."""

    _validate_frames(previous, current, width, height)
    assert previous is not None and current is not None
    prediction = predict(previous, width, height, dx, dy)
    return bytes((current_value - predicted) & 0xFF for current_value, predicted in zip(bytes(current), prediction))


def reconstruct(
    previous: BytesLike | None,
    residual_frame: BytesLike | None,
    width: int,
    height: int,
    dx: int,
    dy: int,
) -> bytes:
    """Reconstruct a frame from the translated prediction and residual."""

    _validate_frames(previous, residual_frame, width, height)
    assert previous is not None and residual_frame is not None
    prediction = predict(previous, width, height, dx, dy)
    return bytes(
        (predicted + residual_value) & 0xFF for predicted, residual_value in zip(prediction, bytes(residual_frame))
    )


__all__ = ["find_best_translation", "predict", "reconstruct", "residual"]
