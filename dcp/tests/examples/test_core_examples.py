"""Tests for core DCP-Python examples and public fixtures."""

from __future__ import annotations

import math
from typing import Optional

import pytest

from dcp.entities.bit import BitStreamCodec
from dcp.entities.codes import (
    AnsCodec,
    CanonicalHuffmanCodec,
    LzCodec,
    LzwCodec,
    RangeCodec,
)
from dcp.errors import InvalidArgumentError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples import example_metrics, example_streams
from examples.audio import mp3_audio_example
from examples.codec_showcase_example import (
    ShowcaseRow,
    extended_codecs,
    sample_payload,
)
from examples.codec_showcase_example import codecs as showcase_codecs
from examples.codec_showcase_example import run as run_showcase
from examples.common import fixture_path
from examples.dna import dna_compression_example
from examples.dna.dna_symbol import DNASymbol
from examples.learned import siren_coordinate_example, tensor_train_coordinate_example
from examples.radio import next_gen_radio_audio_example, shared_dictionary_telemetry_example


def test_example_metrics_psnr_snr_and_relative_error() -> None:
    identical_image = [10, 20, 30, 40]
    assert math.isinf(example_metrics.psnr(identical_image, identical_image))
    noisy_image = [12, 18, 33, 37]
    psnr = example_metrics.psnr(identical_image, noisy_image)
    assert math.isfinite(psnr) and psnr > 0.0
    with pytest.raises(InvalidArgumentError):
        example_metrics.psnr(identical_image, [1, 2])

    original_audio = [100, -100, 200]
    reconstructed_audio = [110, -90, 190]
    snr = example_metrics.snr(original_audio, reconstructed_audio)
    assert math.isfinite(snr) and snr > 0.0
    assert math.isinf(example_metrics.snr(original_audio, original_audio))
    with pytest.raises(InvalidArgumentError):
        example_metrics.snr(original_audio, [100, -100])

    expected = [1.0, 2.0]
    assert example_metrics.relative_error(expected, expected) == 0.0
    assert example_metrics.relative_error(expected, [1.5, 1.5]) > 0.0
    assert example_metrics.relative_error([0.0, 0.0], [1.0, 1.0]) == 0.0
    with pytest.raises(InvalidArgumentError):
        example_metrics.relative_error(expected, [1.0])


def test_example_streams_encode_and_decode_with_range_codec() -> None:
    payload = b"example streams payload " * 4
    codec = RangeCodec()
    encoded = example_streams.encode(codec, payload)
    assert example_streams.decode(codec, encoded, len(payload)) == payload


def test_example_streams_int_varints_reuse_base128_encoding() -> None:
    values = [-(1 << 31), -1000, -1, 0, 1, 127, 128, 16384, (1 << 31) - 1]
    encoded = example_streams.to_varints(values)
    assert example_streams.from_varints(encoded, len(values)) == values

    stream = bytearray()
    for value in values:
        example_streams.write_varint(stream, value)
    assert bytes(stream) == encoded

    position = 0
    for value in values:
        decoded, position = example_streams.read_varint(encoded, position)
        assert decoded == value
    assert position == len(encoded)

    with pytest.raises(InvalidArgumentError):
        example_streams.to_varints([1 << 31])
    with pytest.raises(InvalidArgumentError):
        example_streams.from_varints(b"", -1)
    with pytest.raises(InvalidArgumentError):
        example_streams.from_varints(b"\x80", 1)
    with pytest.raises(InvalidArgumentError):
        example_streams.from_varints(bytes([0x80, 0x80, 0x80, 0x80, 0x80, 0]), 1)
    with pytest.raises(InvalidArgumentError):
        example_streams.read_varint(b"\x01", 1)
    with pytest.raises(InvalidArgumentError):
        example_streams.read_varint(b"", 0)


def test_dna_tp53_symbolic_compression() -> None:
    fragment = dna_compression_example.TP53_FRAGMENT
    encoded = dna_compression_example.encode(fragment)
    assert dna_compression_example.decode(encoded) == fragment
    symbols = dna_compression_example.strand(fragment)
    assert symbols[0] is DNASymbol.C
    assert len(encoded) < len(fragment) // 2

    summary = dna_compression_example.run()
    assert summary.round_trip
    assert summary.bases == len(fragment)
    assert summary.encoded_bytes == len(encoded)


def test_dna_multiton_uniqueness_and_reverse_mapping() -> None:
    assert DNASymbol.A.index_value == 0
    assert DNASymbol.C.index_value == 0
    assert DNASymbol.A is not DNASymbol.C
    assert DNASymbol.A != DNASymbol.C
    assert DNASymbol.from_base("A") is DNASymbol.A
    assert DNASymbol.from_key(2) is DNASymbol.G
    assert DNASymbol.from_index(3) is DNASymbol.T
    with pytest.raises(InvalidArgumentError):
        DNASymbol.from_base("X")
    with pytest.raises(InvalidArgumentError):
        DNASymbol.from_key(4)

    alphabet = DNASymbol.alphabet()
    assert alphabet.size == 4
    assert alphabet.get("A") is DNASymbol.A
    assert alphabet.key_of(DNASymbol.A) == "A"
    assert alphabet.key_of(DNASymbol.C) == "C"
    assert alphabet.key_of(DNASymbol.G) == "G"
    assert alphabet.key_of(DNASymbol.T) == "T"
    assert alphabet.intern("A") is DNASymbol.A
    assert alphabet.size == 4
    assert str(DNASymbol.G) == "G"
    assert repr(DNASymbol.T) == "DNASymbol('T')"


def test_dna_symbol_bit_serialization_and_empty_single_strands() -> None:
    output = ByteArrayBitOutputStream()
    for base in "ACGT":
        DNASymbol.from_base(base).write_to(output)
    input_stream = ByteArrayBitInputStream(output.to_bytes())
    decoded = [DNASymbol.read_from(input_stream) for _ in range(4)]
    assert decoded == [DNASymbol.A, DNASymbol.C, DNASymbol.G, DNASymbol.T]

    empty = dna_compression_example.encode("")
    assert dna_compression_example.decode(empty) == ""
    single = dna_compression_example.encode("G")
    assert dna_compression_example.decode(single) == "G"
    assert dna_compression_example.bases([DNASymbol.G]) == "G"
    with pytest.raises(InvalidArgumentError):
        dna_compression_example.strand("AX")


def test_mp3_style_audio_encoding_roundtrip() -> None:
    original = mp3_audio_example.sample_audio(8000, mp3_audio_example.FRAME_SIZE * 4)
    encoded = mp3_audio_example.encode(original)
    decoded = mp3_audio_example.decode(encoded)
    assert len(original) == len(decoded)
    snr = mp3_audio_example.snr(original, decoded)
    assert snr > 20.0, f"Audio SNR too low: {snr}"
    assert len(encoded) < len(original) * 2

    summary = mp3_audio_example.run()
    assert summary.samples == len(original)
    assert summary.raw_pcm_bytes == len(original) * 2
    assert summary.encoded_bytes > 0
    assert summary.snr > 20.0


def test_mp3_style_audio_on_public_speech_commands_wav() -> None:
    wav = fixture_path("public/speech-commands/bed.wav").read_bytes()
    original = mp3_audio_example.read_mono_wav(wav)
    assert len(original) > 1000
    encoded = mp3_audio_example.encode(original)
    decoded = mp3_audio_example.decode(encoded)
    assert len(original) == len(decoded)
    snr = mp3_audio_example.snr(original, decoded)
    assert snr > 15.0, f"Public WAV audio SNR too low: {snr}"
    assert len(encoded) < len(original) * 2


def test_mp3_audio_validation_errors() -> None:
    with pytest.raises(InvalidArgumentError):
        mp3_audio_example.decode(b"BADMAGIC" + b"\x00" * 4)
    with pytest.raises(InvalidArgumentError):
        mp3_audio_example.read_mono_wav(b"RIFF")
    with pytest.raises(InvalidArgumentError):
        mp3_audio_example.read_mono_wav(b"RIFF" + b"\x00" * 8)


def test_siren_training_improves_loss() -> None:
    model = siren_coordinate_example.train()
    assert model.final_loss < model.initial_loss
    assert math.isfinite(model.evaluate(0.25))
    assert model.parameter_count == 48
    assert len(model.input_weights) == 16
    assert len(model.input_biases) == 16
    assert len(model.output_weights) == 16

    summary = siren_coordinate_example.run()
    assert summary.parameters == 48
    assert summary.final_loss < summary.initial_loss
    assert math.isfinite(summary.sample)
    assert summary.target == pytest.approx(math.sin(math.pi * 0.25))


def test_quantized_tensor_train_coordinate_queries() -> None:
    result = tensor_train_coordinate_example.run()
    assert result.grid_size == 16
    assert result.parameter_count == 96
    assert result.packed_bytes > 0
    assert result.query_count == 6
    assert result.pack_round_trip
    assert result.max_abs_error < 0.5, f"Expected useful INT4 coordinate approximation: {result.max_abs_error}"
    assert result.core_versus_dense_error < 1.0e-9, (
        f"Core query should agree with dense contraction: {result.core_versus_dense_error}"
    )


def test_next_gen_radio_audio_showcase() -> None:
    result = next_gen_radio_audio_example.run()
    assert result.rvq_stages == 4
    assert 0.0 <= result.rvq_relative_error < 0.5
    assert result.aprs_decoded == 39123456
    assert result.ft8_valid
    assert result.ft8_corrupt_rejected
    assert result.semantic_scales == 2
    assert result.semantic_relative_error < 0.5
    assert result.semantic_frame_round_trip
    assert len(result.semantic_layer_errors) == result.semantic_scales + 1
    assert result.semantic_layer_errors[0] > result.semantic_layer_errors[result.semantic_scales]
    assert result.semantic_layer_errors[result.semantic_scales] == result.semantic_relative_error
    assert result.semantic_prefix_unread_bytes > 0
    assert result.vocoder_sinusoids > 0
    assert result.vocoder_snr > 10.0, f"Vocoder SNR too low: {result.vocoder_snr}"
    assert result.vocoder_coded_snr > 8.0, f"Coded vocoder SNR too low: {result.vocoder_coded_snr}"
    assert result.ldpc_valid
    assert result.ldpc_corrupt_rejected
    assert result.fountain_blocks == 10
    assert result.fountain_lt_decoded
    assert result.aprs_telemetry == "TtM)"


def test_incremental_telemetry_frames_share_one_dictionary() -> None:
    result = shared_dictionary_telemetry_example.run()
    assert result.frame_count == 4
    assert result.dictionary_bytes == 4096
    assert result.round_trip
    assert result.encoded_frame_bytes > 0
    assert result.full_frame_encoded_bytes > result.encoded_frame_bytes
    assert result.raw_frame_bytes == 4 * 4096
    assert result.wire_bytes == result.dictionary_bytes + result.encoded_frame_bytes


def test_codec_showcase_core_codecs_roundtrip_public_jpeg() -> None:
    payload = fixture_path("public/libjpeg-turbo/testorig.jpg").read_bytes()
    compressed = 0
    for codec in showcase_codecs():
        encoded = example_streams.encode(codec, payload)
        decoded = example_streams.decode(codec, encoded, len(payload))
        assert decoded == payload, type(codec).__name__
        if len(encoded) < len(payload):
            compressed += 1
    assert compressed >= 1, "Expected a codec to compress a real JPEG fixture"


def test_codec_showcase_core_codecs_roundtrip_synthetic_payload() -> None:
    payload = sample_payload()
    for codec in showcase_codecs():
        encoded = example_streams.encode(codec, payload)
        decoded = example_streams.decode(codec, encoded, len(payload))
        assert decoded == payload, type(codec).__name__
    rows = run_showcase()
    assert len(rows) == 8
    assert all(isinstance(row, ShowcaseRow) for row in rows)
    assert all(row.round_trip for row in rows)
    assert all(row.input_bytes == len(payload) for row in rows)
    assert [row.name for row in rows] == [
        "HuffmanCodec",
        "CanonicalHuffmanCodec",
        "RangeCodec",
        "LzCodec",
        "LzwCodec",
        "BrotliCodec",
        "SnappyCodec",
        "ZstandardCodec",
    ]


def test_codec_showcase_extended_codecs_roundtrip_realistic_text() -> None:
    payload = (
        b"Extended codecs: Tunstall, PPM, ACB, CTW, BPE, ANS, adaptive Huffman and "
        b"interleaved ANS compress symbolic and textual streams. "
    )
    for codec in extended_codecs():
        encoded = example_streams.encode(codec, payload)
        decoded = example_streams.decode(codec, encoded, len(payload))
        assert decoded == payload, type(codec).__name__


def _roundtrip_with_core_codecs(payload: bytes) -> None:
    codec_list: list[BitStreamCodec[Optional[int]]] = [
        RangeCodec(),
        LzCodec(),
        LzwCodec(),
        CanonicalHuffmanCodec(),
        AnsCodec(),
    ]
    for codec in codec_list:
        encoded = example_streams.encode(codec, payload)
        decoded = example_streams.decode(codec, encoded, len(payload))
        assert decoded == payload, type(codec).__name__


def test_real_format_mp4_fixture_signature_and_codecs() -> None:
    file_bytes = fixture_path("public/videolan/90rotation.mp4").read_bytes()
    assert len(file_bytes) > 1000
    assert file_bytes[4:8] == b"ftyp"
    _roundtrip_with_core_codecs(file_bytes)


def test_real_format_vvc_fixture_signature_and_codecs() -> None:
    file_bytes = fixture_path("public/videolan/bbb_360p.vvc").read_bytes()
    assert len(file_bytes) > 1000
    assert b"\x00\x00\x00\x01" in file_bytes
    _roundtrip_with_core_codecs(file_bytes)


def test_real_format_jpeg2000_fixture_signature_and_codecs() -> None:
    file_bytes = fixture_path("public/openjpeg/gray.j2k").read_bytes()
    assert len(file_bytes) > 20
    assert file_bytes[0] == 0xFF
    assert file_bytes[1] == 0x4F
    _roundtrip_with_core_codecs(file_bytes)
