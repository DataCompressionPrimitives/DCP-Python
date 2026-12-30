"""Next-generation video example combining MP4 GOPs, VVC intra, latents and grain."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.entities.video import FilmGrainSideChannel, LatentTemporalConditioner
from examples.example_metrics import psnr
from examples.video.mp4_bp_frame_example import Mp4BpFrameExample, sample_frame
from examples.video.vvc_frame_codec import VvcFrameCodec

FRAME_WIDTH = 32
FRAME_HEIGHT = 32
FRAME_SIZE = FRAME_WIDTH * FRAME_HEIGHT


@dataclass(frozen=True)
class NextGenVideoResult:
    """Summary of the combined next-generation video pipeline."""

    frame_count: int
    mp4_bytes: int
    mp4_exact: bool
    latent_values: int
    latent_max_error: int
    grain_samples: int
    vvc_psnr: float


Result = NextGenVideoResult


class NextGenVideoExample:
    """Run the combined MP4, VVC, latent and film-grain video showcase."""

    @staticmethod
    def run() -> NextGenVideoResult:
        frames = [sample_frame(frame) for frame in range(8)]
        mp4_encoded = Mp4BpFrameExample.encode(frames)
        mp4_decoded = Mp4BpFrameExample.decode(mp4_encoded)
        exact = len(mp4_decoded) == len(frames)
        for index in range(len(frames)):
            if not exact:
                break
            exact = frames[index] == mp4_decoded[index]

        temporal_frames: list[int] = []
        for frame in frames:
            temporal_frames.extend(byte & 0xFF for byte in frame)
        latent = LatentTemporalConditioner.downsample8(temporal_frames, FRAME_SIZE)
        expanded = LatentTemporalConditioner.upsample8(latent, len(frames), FRAME_SIZE)
        max_error = 0
        for index in range(len(temporal_frames)):
            max_error = max(max_error, abs(temporal_frames[index] - expanded[index]))

        inter = [byte & 0xFF for byte in frames[0]]
        intra = [byte & 0xFF for byte in frames[1]]
        refreshed_blocks = [block % 3 == 0 for block in range(FRAME_SIZE // 4)]
        _blended = LatentTemporalConditioner.blend_refresh(inter, intra, 4, refreshed_blocks)

        grain = FilmGrainSideChannel(32, 96, 0x5EED).generate(FRAME_SIZE)
        pixels = [byte & 0xFF for byte in frames[0]]
        vvc_encoded = VvcFrameCodec.encode(FRAME_WIDTH, FRAME_HEIGHT, pixels, 8.0)
        vvc_decoded = VvcFrameCodec.decode(vvc_encoded)
        return NextGenVideoResult(
            frame_count=len(frames),
            mp4_bytes=len(mp4_encoded),
            mp4_exact=exact,
            latent_values=len(latent),
            latent_max_error=max_error,
            grain_samples=len(grain),
            vvc_psnr=psnr(pixels, vvc_decoded),
        )


def run() -> NextGenVideoResult:
    """Run the combined next-generation video pipeline."""

    return NextGenVideoExample.run()


__all__ = [
    "FRAME_HEIGHT",
    "FRAME_SIZE",
    "FRAME_WIDTH",
    "NextGenVideoExample",
    "NextGenVideoResult",
    "Result",
    "run",
]
