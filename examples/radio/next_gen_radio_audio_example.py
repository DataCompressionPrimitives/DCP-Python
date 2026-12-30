"""Audio/radio showcase: RVQ, semantic RVQ, vocoder, APRS, FT8 and fountain coding."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from dcp.entities.audio import FactorizedRvq, SemanticAudioRvq, SinusoidalVocoder
from dcp.entities.bit import ProgressiveHint
from dcp.entities.radio import AprsBase91, Ft8CrcFrame, Ft8Ldpc, XorFountainCodec
from dcp.entities.radio.xor_fountain_codec import Decoder as XorFountainDecoder
from dcp.entities.signal import DiscreteCosineTransform
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.audio.mp3_audio_example import sample_audio
from examples.example_metrics import relative_error, snr


@dataclass(frozen=True)
class NextGenRadioResult:
    """Summary of the audio/radio showcase pipeline."""

    rvq_stages: int
    rvq_relative_error: float
    semantic_scales: int
    semantic_relative_error: float
    semantic_frame_round_trip: bool
    semantic_layer_errors: tuple[float, ...]
    semantic_prefix_unread_bytes: int
    vocoder_sinusoids: int
    vocoder_snr: float
    vocoder_coded_snr: float
    aprs_telemetry: str
    aprs_decoded: int
    ft8_valid: bool
    ft8_corrupt_rejected: bool
    ldpc_valid: bool
    ldpc_corrupt_rejected: bool
    fountain_blocks: int
    fountain_lt_decoded: bool


def _to_float32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def _as_float32_vector(values: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    return tuple(_to_float32(value) for value in values)


def run() -> NextGenRadioResult:
    """Run the audio/radio showcase and return its summary."""

    samples = sample_audio(8000, 576)
    frame = [sample / 32768.0 for sample in samples]
    spectrum = DiscreteCosineTransform.forward(frame)
    vector = [_to_float32(spectrum[0]), _to_float32(spectrum[1])]
    normalized = _as_float32_vector(FactorizedRvq.normalize(vector))
    stage: list[list[float]] = []
    for direction in range(8):
        angle = direction * math.pi / 4.0
        stage.append([_to_float32(math.cos(angle)), _to_float32(math.sin(angle))])
    codebooks = [stage, stage, stage, stage]
    rvq = FactorizedRvq.quantize(normalized, codebooks)
    reconstructed = _as_float32_vector(FactorizedRvq.reconstruct(rvq.indices, codebooks))
    rvq_relative_error = relative_error(normalized, reconstructed)

    coarse_semantic = [[1.0, 0.0], [0.0, 1.0]]
    semantic_vector = [
        _to_float32(normalized[0] * 2.0),
        _to_float32(normalized[1] * 2.0),
    ]
    semantic_scales = [[stage], [stage]]
    semantic_frame = SemanticAudioRvq.quantize_frame(
        semantic_vector,
        coarse_semantic,
        semantic_scales,
    )
    semantic_reconstructed = _as_float32_vector(
        SemanticAudioRvq.reconstruct(semantic_frame, coarse_semantic, semantic_scales)
    )
    output = ByteArrayBitOutputStream()
    SemanticAudioRvq.write_frame(output, semantic_frame)
    semantic_frame_bytes = output.to_bytes()
    decoded = SemanticAudioRvq.read_frame(ByteArrayBitInputStream(semantic_frame_bytes))
    decoded_reconstruction = _as_float32_vector(SemanticAudioRvq.reconstruct(decoded, coarse_semantic, semantic_scales))
    semantic_frame_round_trip = semantic_reconstructed == decoded_reconstruction

    semantic_layer_errors: list[float] = []
    semantic_prefix_unread_bytes = 0
    for layer in range(len(semantic_scales) + 1):
        hint = ProgressiveHint.with_limits(2, None, layer)
        prefix_input = ByteArrayBitInputStream(semantic_frame_bytes)
        prefix = SemanticAudioRvq.read_frame(prefix_input, hint)
        prefix_reconstruction = _as_float32_vector(
            SemanticAudioRvq.reconstruct(prefix, coarse_semantic, semantic_scales, hint)
        )
        semantic_layer_errors.append(relative_error(semantic_vector, prefix_reconstruction))
        if layer == 1:
            semantic_prefix_unread_bytes = prefix_input.available

    vocoder_input = sample_audio(8000, 256)
    vocoder_frame = SinusoidalVocoder.analyze(vocoder_input, 8000, 3)
    vocoder_synthesized = SinusoidalVocoder.synthesize(vocoder_frame)
    vocoder_snr = snr(vocoder_input, vocoder_synthesized)
    vocoder_output = ByteArrayBitOutputStream()
    SinusoidalVocoder.encode_to(vocoder_output, vocoder_frame)
    decoded_vocoder = SinusoidalVocoder.decode_from(ByteArrayBitInputStream(vocoder_output.to_bytes()))
    coded_synthesized = SinusoidalVocoder.synthesize(decoded_vocoder)
    vocoder_coded_snr = snr(vocoder_input, coded_synthesized)

    telemetry = AprsBase91.encode(39123456, 4)
    aprs_decoded = AprsBase91.decode(telemetry)

    payload = [False] * Ft8CrcFrame.PAYLOAD_BITS
    message = b"CQ K1ABC"
    for bit in range(Ft8CrcFrame.PAYLOAD_BITS):
        byte_index = (bit // 8) % len(message)
        payload[bit] = ((message[byte_index] >> (7 - (bit % 8))) & 1) != 0
    framed = Ft8CrcFrame.append_crc(payload)
    ft8_valid = Ft8CrcFrame.verify(framed)
    codeword = Ft8Ldpc.encode(framed)
    ldpc_valid = Ft8Ldpc.verify(codeword)
    corrupted_codeword = list(codeword)
    corrupted_codeword[173] = not corrupted_codeword[173]
    ldpc_corrupt_rejected = not Ft8Ldpc.verify(corrupted_codeword)
    framed[0] = not framed[0]
    ft8_corrupt_rejected = not Ft8CrcFrame.verify(framed)

    fountain_data = bytes((index * 31 + 7) & 0xFF for index in range(600))
    block_size = 64
    block_count = (len(fountain_data) + block_size - 1) // block_size
    symbols = XorFountainCodec.encode(fountain_data, block_size, block_count * 5, 12345)
    fountain_decoder = XorFountainDecoder(block_count, block_size)
    for symbol in symbols[block_count:]:
        fountain_decoder.add_symbol(symbol)
    fountain_lt_decoded = fountain_decoder.is_complete and (
        fountain_data == fountain_decoder.decode(len(fountain_data))
    )

    return NextGenRadioResult(
        rvq_stages=len(codebooks),
        rvq_relative_error=rvq_relative_error,
        semantic_scales=len(semantic_scales),
        semantic_relative_error=relative_error(semantic_vector, semantic_reconstructed),
        semantic_frame_round_trip=semantic_frame_round_trip,
        semantic_layer_errors=tuple(semantic_layer_errors),
        semantic_prefix_unread_bytes=semantic_prefix_unread_bytes,
        vocoder_sinusoids=len(vocoder_frame.sinusoids),
        vocoder_snr=vocoder_snr,
        vocoder_coded_snr=vocoder_coded_snr,
        aprs_telemetry=telemetry,
        aprs_decoded=aprs_decoded,
        ft8_valid=ft8_valid,
        ft8_corrupt_rejected=ft8_corrupt_rejected,
        ldpc_valid=ldpc_valid,
        ldpc_corrupt_rejected=ldpc_corrupt_rejected,
        fountain_blocks=block_count,
        fountain_lt_decoded=bool(fountain_lt_decoded),
    )


__all__ = ["NextGenRadioResult", "run"]
