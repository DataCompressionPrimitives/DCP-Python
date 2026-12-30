"""Audio coding examples."""

from examples.audio.mp3_audio_example import (
    FRAME_SIZE,
    MAGIC,
    Mp3AudioSummary,
    decode,
    encode,
    read_mono_wav,
    run,
    sample_audio,
    snr,
)

__all__ = [
    "FRAME_SIZE",
    "MAGIC",
    "Mp3AudioSummary",
    "decode",
    "encode",
    "read_mono_wav",
    "run",
    "sample_audio",
    "snr",
]
