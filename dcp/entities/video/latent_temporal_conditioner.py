"""Deterministic temporal latent conditioning and refresh block selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError

_TEMPORAL_SCALE = 8
_SHORT_MIN = -32768
_SHORT_MAX = 32767


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


class LatentTemporalConditioner:
    """Integer 1/8-frame-rate temporal downsampling and refresh blending."""

    TEMPORAL_SCALE = _TEMPORAL_SCALE

    @staticmethod
    def downsample8(frames: Sequence[int], frame_length: int) -> list[int]:
        """Average each group of eight short frames into integer latents."""

        if frames is None or frame_length <= 0:
            raise InvalidArgumentError("Frames and frame length must be valid.")
        if len(frames) % (frame_length * _TEMPORAL_SCALE) != 0:
            raise InvalidArgumentError("Frame count must be a multiple of eight.")
        output_frames = len(frames) // (frame_length * _TEMPORAL_SCALE)
        latent = [0] * (output_frames * frame_length)
        for frame in range(output_frames):
            for pixel in range(frame_length):
                total = 0
                for sample in range(_TEMPORAL_SCALE):
                    total += frames[(frame * _TEMPORAL_SCALE + sample) * frame_length + pixel]
                latent[frame * frame_length + pixel] = _java_round(total / _TEMPORAL_SCALE)
        return latent

    @staticmethod
    def upsample8(latent: Sequence[int], output_frame_count: int, frame_length: int) -> list[int]:
        """Repeat each latent frame eight times, clamping to 16-bit samples."""

        if latent is None or output_frame_count < 0 or frame_length <= 0 or len(latent) % frame_length != 0:
            raise InvalidArgumentError("Invalid latent expansion arguments.")
        latent_frames = len(latent) // frame_length
        if latent_frames == 0 and output_frame_count > 0:
            raise InvalidArgumentError("Empty latent cannot expand to frames.")
        frames = [0] * (output_frame_count * frame_length)
        for frame in range(output_frame_count):
            latent_frame = min(latent_frames - 1, frame // _TEMPORAL_SCALE)
            for pixel in range(frame_length):
                value = latent[latent_frame * frame_length + pixel]
                frames[frame * frame_length + pixel] = max(_SHORT_MIN, min(_SHORT_MAX, value))
        return frames

    @staticmethod
    def blend_refresh(
        inter: Sequence[int],
        intra: Sequence[int],
        block_size: int,
        refreshed_blocks: Sequence[bool],
    ) -> list[int]:
        """Select intra samples for refreshed blocks and inter samples otherwise."""

        if inter is None or intra is None or refreshed_blocks is None:
            raise InvalidArgumentError("Refresh inputs must not be null.")
        if (
            len(inter) != len(intra)
            or block_size <= 0
            or len(inter) % block_size != 0
            or len(refreshed_blocks) != len(inter) // block_size
        ):
            raise InvalidArgumentError("Invalid refresh block dimensions.")
        result = [0] * len(inter)
        for block in range(len(refreshed_blocks)):
            start = block * block_size
            source = intra if refreshed_blocks[block] else inter
            result[start : start + block_size] = source[start : start + block_size]
        return result
