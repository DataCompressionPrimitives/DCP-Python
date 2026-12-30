"""Incremental telemetry frames under RFC 9842 shared-dictionary framing."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.entities.codes import DcbCodec, DczCodec, SharedDictionaryHint
from examples.example_streams import decode_with_hint, encode_with_hint

_FRAME_SIZE = 4096
_FRAME_COUNT = 4
_UPDATE_WIDTH = 24


@dataclass(frozen=True)
class SharedDictionaryTelemetryResult:
    """Summary of shared-dictionary telemetry frame compression."""

    dictionary_bytes: int
    frame_count: int
    raw_frame_bytes: int
    encoded_frame_bytes: int
    full_frame_encoded_bytes: int
    wire_bytes: int
    round_trip: bool


def _signed_byte(value: int) -> int:
    return value - 256 if value >= 128 else value


def run() -> SharedDictionaryTelemetryResult:
    """Run the shared-dictionary telemetry demo and return its summary."""

    dictionary = bytes(40 + ((index % 16) * 3) for index in range(_FRAME_SIZE))
    frames: list[bytes] = []
    residuals: list[bytes] = []
    update_start = _FRAME_SIZE - _UPDATE_WIDTH
    for frame in range(_FRAME_COUNT):
        frame_bytes = bytearray(dictionary)
        residual_bytes = bytearray(_FRAME_SIZE)
        start = (frame * 53) % (update_start + 1)
        for offset in range(_UPDATE_WIDTH):
            index = start + offset
            delta = ((index * 3 + frame) % 7) - 3
            frame_bytes[index] = (dictionary[index] + delta) & 0xFF
            residual_bytes[index] = delta & 0xFF
        frames.append(bytes(frame_bytes))
        residuals.append(bytes(residual_bytes))

    encoded_frame_bytes = 0
    full_frame_encoded_bytes = 0
    round_trip = True
    hint = SharedDictionaryHint(dictionary, _FRAME_SIZE)
    for frame in range(_FRAME_COUNT):
        codec = DczCodec() if (frame & 1) == 0 else DcbCodec()
        encoded = encode_with_hint(codec, hint, residuals[frame])
        encoded_frame_bytes += len(encoded)
        full_encoded = encode_with_hint(codec, hint, frames[frame])
        full_frame_encoded_bytes += len(full_encoded)
        decoded_residual = decode_with_hint(codec, hint, encoded)
        reconstructed = bytes(
            (dictionary[index] + _signed_byte(decoded_residual[index])) & 0xFF for index in range(_FRAME_SIZE)
        )
        round_trip = round_trip and frames[frame] == reconstructed
    raw_frame_bytes = _FRAME_COUNT * _FRAME_SIZE
    return SharedDictionaryTelemetryResult(
        dictionary_bytes=len(dictionary),
        frame_count=_FRAME_COUNT,
        raw_frame_bytes=raw_frame_bytes,
        encoded_frame_bytes=encoded_frame_bytes,
        full_frame_encoded_bytes=full_frame_encoded_bytes,
        wire_bytes=len(dictionary) + encoded_frame_bytes,
        round_trip=round_trip,
    )


__all__ = ["SharedDictionaryTelemetryResult", "run"]
