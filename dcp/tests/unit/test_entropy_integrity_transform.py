"""Tests for entropy models, integrity checks, transforms and seekable chunks."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import pytest

from dcp.entities.bit import (
    Bit,
    BitBuffer,
    BitStreamCodec,
    ProgressiveHint,
    SeekableChunkCodec,
)
from dcp.entities.bit.seekable_chunk_codec import Hint as SeekableChunkHint
from dcp.entities.entropy import (
    AdaptiveFrequencyModel,
    AnsFrequencyTable,
    ArithmeticCodingEngine,
    Decoder,
    Encoder,
    LaplaceLatentEntropyModel,
    LatentEntropyModel,
    LatentHyperprior,
    LatentResidualCodec,
)
from dcp.entities.integrity import Crc, Sha256
from dcp.entities.transform import (
    BitStreamTransform,
    ChainedBitStreamCodec,
    Node,
    TransformGraphCodec,
)
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream


def _checked_int_length(hint: Optional[int], name: str) -> int:
    if hint is None or hint < 0:
        raise InvalidArgumentError(f"{name} length hint must be non-negative.")
    if hint > (1 << 31) - 1:
        raise InvalidArgumentError(f"{name} length hint exceeds {(1 << 31) - 1}. Value: {hint}")
    return int(hint)


class CopyCodec(BitStreamCodec[Optional[int]]):
    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        for _ in range(_checked_int_length(hint, "CopyCodec")):
            output.write_byte(input.read_byte())

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: Optional[int]) -> None:
        for _ in range(_checked_int_length(hint, "CopyCodec")):
            output.write_byte(input.read_byte())


class XorTransform(BitStreamTransform[Optional[int]]):
    def __init__(self, key: int) -> None:
        self.key = key

    def forward(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        for _ in range(_checked_int_length(hint, "XorTransform")):
            output.write_byte((input.read_byte() ^ self.key) & 0xFF)

    def inverse(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        self.forward(output, input, hint)


class AddTransform(BitStreamTransform[Optional[int]]):
    def __init__(self, key: int) -> None:
        self.key = key

    def forward(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        for _ in range(_checked_int_length(hint, "AddTransform")):
            output.write_byte((input.read_byte() + self.key) & 0xFF)

    def inverse(self, output: BitOutputStream, input: BitInputStream, hint: Optional[int]) -> None:
        for _ in range(_checked_int_length(hint, "AddTransform")):
            output.write_byte((input.read_byte() - self.key) & 0xFF)


class UniformModel(LatentEntropyModel):
    def __init__(self, alphabet_size: int, probability: float) -> None:
        self._alphabet_size = alphabet_size
        self._probability = probability

    @property
    def alphabet_size(self) -> int:
        return self._alphabet_size

    def probability(self, symbol: int) -> float:
        if symbol < 0 or symbol >= self._alphabet_size:
            return 0.0
        return self._probability


class BadModel(LatentEntropyModel):
    def __init__(self, alphabet_size: int, probability: float) -> None:
        self._alphabet_size = alphabet_size
        self._probability = probability

    @property
    def alphabet_size(self) -> int:
        return self._alphabet_size

    def probability(self, symbol: int) -> float:
        return self._probability


def encode(codec: BitStreamCodec[Optional[int]], data: bytes, hint: Optional[int] = None) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(data), len(data) if hint is None else hint)
    return output.to_bytes()


def decode(codec: BitStreamCodec[Optional[int]], data: bytes, length: int) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(data), output, length)
    return output.to_bytes()


def test_adaptive_frequency_model() -> None:
    model = AdaptiveFrequencyModel()
    assert model.total == 256
    assert [model.frequency(symbol) for symbol in range(256)] == [1] * 256
    assert model.cumulative(0) == 0
    assert model.cumulative(10) == 10
    assert model.cumulative(256) == 256
    assert model.symbol_for_value(0) == 0
    assert model.symbol_for_value(10) == 10
    assert model.symbol_for_value(255) == 255

    model.update(0)
    assert model.total == 257
    assert model.frequency(0) == 2
    assert model.cumulative(1) == 2
    assert model.symbol_for_value(1) == 0
    assert model.symbol_for_value(2) == 1

    for bad in (-1, 256):
        with pytest.raises(IndexOutOfBoundsError):
            model.frequency(bad)
        with pytest.raises(IndexOutOfBoundsError):
            model.update(bad)
    with pytest.raises(IndexOutOfBoundsError):
        model.cumulative(-1)
    with pytest.raises(IndexOutOfBoundsError):
        model.cumulative(257)
    with pytest.raises(InvalidArgumentError):
        model.symbol_for_value(257)


def test_adaptive_frequency_model_rescale() -> None:
    model = AdaptiveFrequencyModel()
    for _ in range(32512):
        model.update(0)
    assert model.total == 16512
    assert model.frequency(0) == 16257
    assert model.frequency(1) == 1
    assert sum(model.frequency(symbol) for symbol in range(256)) == model.total


def test_ans_frequency_table() -> None:
    counts = [0] * 256
    counts[10] = 1
    counts[20] = 3
    frequencies = AnsFrequencyTable.normalize(counts, 4)
    assert frequencies[10] == 1024
    assert frequencies[20] == 3072
    assert frequencies[0] == 0
    assert sum(frequencies) == AnsFrequencyTable.TOTAL_FREQUENCY

    single = [0] * 256
    single[5] = 7
    frequencies = AnsFrequencyTable.normalize(single, 7)
    assert frequencies[5] == AnsFrequencyTable.TOTAL_FREQUENCY
    assert frequencies[4] == 0

    equal = [0] * 256
    equal[1] = equal[2] = equal[3] = 1
    frequencies = AnsFrequencyTable.normalize(equal, 3)
    assert (frequencies[1], frequencies[2], frequencies[3]) == (1366, 1365, 1365)
    assert sum(frequencies) == AnsFrequencyTable.TOTAL_FREQUENCY

    decrement = [0] * 256
    decrement[0] = decrement[1] = 1
    frequencies = AnsFrequencyTable.normalize(decrement, 1)
    assert frequencies[0] == 2048
    assert frequencies[1] == 2048
    cumulative = AnsFrequencyTable.cumulative(frequencies)
    assert cumulative[:3] == [0, 2048, 4096]

    with pytest.raises(IndexOutOfBoundsError):
        AnsFrequencyTable.normalize(counts[:10], 4)
    with pytest.raises(IndexOutOfBoundsError):
        AnsFrequencyTable.cumulative([1, 2, 3])
    with pytest.raises(InvalidArgumentError):
        AnsFrequencyTable.normalize(counts, 0)
    with pytest.raises(InvalidArgumentError):
        AnsFrequencyTable.normalize([0] * 256, 1)


def test_arithmetic_coding_engine_roundtrip_and_errors() -> None:
    symbols = [0, 2, 3, 1, 0, 3, 2, 2, 1, 0, 3, 3, 1]
    output = ByteArrayBitOutputStream()
    encoder = ArithmeticCodingEngine.Encoder(output)
    assert Encoder is ArithmeticCodingEngine.Encoder
    for symbol in symbols:
        encoder.encode(symbol, symbol + 1, 4)
    encoder.finish()
    output.write_bytes(b"\x00\x00\x00\x00")

    decoder = ArithmeticCodingEngine.Decoder(ByteArrayBitInputStream(output.to_bytes()))
    assert Decoder is ArithmeticCodingEngine.Decoder
    for expected in symbols:
        value = decoder.value(4)
        assert value == expected
        decoder.update(value, value + 1, 4)

    with pytest.raises(InvalidArgumentError):
        ArithmeticCodingEngine.Encoder(ByteArrayBitOutputStream()).encode(0, 1, 0)
    with pytest.raises(InvalidArgumentError):
        ArithmeticCodingEngine.Encoder(ByteArrayBitOutputStream()).encode(0, 1, -1)
    with pytest.raises(InvalidArgumentError):
        ArithmeticCodingEngine.Decoder(ByteArrayBitInputStream(b"\x00" * 8)).value(0)
    with pytest.raises(InvalidArgumentError):
        ArithmeticCodingEngine.Decoder(ByteArrayBitInputStream(b"\x00" * 8)).update(0, 1, 0)


def test_laplace_latent_entropy_model_and_hyperprior() -> None:
    for bad_scale in (0.0, -1.0, math.nan, math.inf, None):
        with pytest.raises(InvalidArgumentError):
            LaplaceLatentEntropyModel(4, bad_scale)
    with pytest.raises(InvalidArgumentError):
        LaplaceLatentEntropyModel(0, 1.0)
    with pytest.raises(InvalidArgumentError):
        LaplaceLatentEntropyModel.with_hyperprior(4, None)

    hyperprior = LatentHyperprior(2.0)
    model = LaplaceLatentEntropyModel(4, hyperprior)
    assert model.alphabet_size == 4
    assert len(model) == 4
    assert model.scale == 2.0
    assert model.probability(-1) == 0.0
    assert model.probability(4) == 0.0
    assert model.probability(0) == 1.0
    assert math.isclose(model.probability(2), math.exp(-1.0))
    assert LaplaceLatentEntropyModel.with_hyperprior(4, hyperprior) == model
    assert model != object()
    assert "Laplace" in repr(model)
    for bad in (0.0, -2.0, math.nan, math.inf):
        with pytest.raises(InvalidArgumentError):
            LatentHyperprior(bad)


def test_latent_hyperprior_serialization_roundtrip() -> None:
    hyperprior = LatentHyperprior(1.25)
    output = ByteArrayBitOutputStream()
    hyperprior.write_to(output)
    encoded = output.to_bytes()
    assert encoded.hex() == "3ff4000000000000"
    assert LatentHyperprior.read_from(ByteArrayBitInputStream(encoded)) == hyperprior
    assert LatentHyperprior(1.0).read_from(ByteArrayBitInputStream(encoded)) == hyperprior
    assert hyperprior.scale == 1.25

    with pytest.raises(InvalidArgumentError):
        LatentHyperprior.read_from(ByteArrayBitInputStream(bytes.fromhex("bff0000000000000")))


def test_latent_residual_quantization_and_validation() -> None:
    latents = [0.5, 1.5, -0.5, -1.5]
    predictions = [0.0, 0.0, 0.0, 0.0]
    quantized = LatentResidualCodec.quantize_residuals(latents, predictions, 1.0)
    assert quantized == [1, 2, 0, -1]
    assert LatentResidualCodec.reconstruct(quantized, predictions, 1.0) == [1.0, 2.0, 0.0, -1.0]

    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.quantize_residuals([1.0], [0.0, 1.0], 1.0)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.quantize_residuals(None, [0.0], 1.0)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.reconstruct([1], [0.0, 1.0], 1.0)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.reconstruct(None, [0.0], 1.0)
    for value in ([1.0], [math.nan], [math.inf], [1e20]):
        with pytest.raises(InvalidArgumentError):
            LatentResidualCodec.quantize_residuals(value, [0.0], 1.0 if value[0] != 1.0 else 0.0)


def test_latent_residual_codec_wire_parity() -> None:
    predictions = [0.0, 0.5, -1.0, 2.0, 2.0, -0.25, 4.0, 4.0]
    latents = [0.05, 0.95, -1.02, 1.0, 3.2, -0.4, 4.0, 4.48]
    step_size = 0.1
    model = LaplaceLatentEntropyModel(32, 1.5)
    hyperprior = LatentHyperprior(2.0)
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_to(output, latents, predictions, step_size, hyperprior)
    encoded = output.to_bytes()
    assert encoded.hex() == "3fb999999999999a400000000000000000000008b2b55f38f4dc0000000000"
    decoded = LatentResidualCodec.read_from(ByteArrayBitInputStream(encoded), predictions)
    assert all(abs(latents[i] - decoded[i]) <= step_size / 2 + 1e-9 for i in range(len(latents)))
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_to_with_hyperprior(output, latents, predictions, step_size, hyperprior)
    assert output.to_bytes() == encoded

    predictions2 = [0.0, 1.0, -2.0, 0.5]
    latents2 = [0.12, 0.88, -2.33, 0.49]
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_to(output, latents2, predictions2, 0.1, model)
    encoded2 = output.to_bytes()
    assert encoded2.hex() == "3fb999999999999a00000004d20000000000"
    decoded2 = LatentResidualCodec.read_from(ByteArrayBitInputStream(encoded2), predictions2, model)
    assert all(abs(latents2[i] - decoded2[i]) <= 0.05 + 1e-9 for i in range(len(latents2)))
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_to_with_model(output, latents2, predictions2, 0.1, model)
    assert output.to_bytes() == encoded2

    predictions3 = [1.0, -2.0, 0.5, 10.0]
    latents3 = [1.5, -2.5, 0.0, 8.5]
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_to(output, latents3, predictions3, 0.5, LatentHyperprior(1.0))
    assert LatentResidualCodec.read_from(ByteArrayBitInputStream(output.to_bytes()), predictions3) == latents3


def test_latent_residual_model_and_error_paths() -> None:
    model = UniformModel(8, 1.0)
    residuals = [0, 1, -1, 3, -4, 2, -2]
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_residuals(output, residuals, model)
    encoded = output.to_bytes()
    assert LatentResidualCodec.read_residuals(ByteArrayBitInputStream(encoded), model) == residuals

    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_residuals(output, [], model)
    assert LatentResidualCodec.read_residuals(ByteArrayBitInputStream(output.to_bytes()), model) == []

    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.write_residuals(ByteArrayBitOutputStream(), [100], model)
    for bad_model in (
        BadModel(0, 1.0),
        BadModel(65537, 1.0),
        BadModel(4, math.nan),
        BadModel(4, math.inf),
        BadModel(4, -1.0),
    ):
        with pytest.raises(InvalidArgumentError):
            LatentResidualCodec.write_residuals(ByteArrayBitOutputStream(), [0], bad_model)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.write_residuals(ByteArrayBitOutputStream(), None, model)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.write_residuals(ByteArrayBitOutputStream(), [0], None)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.read_residuals(ByteArrayBitInputStream(b"\x00" * 8), None)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.read_residuals(ByteArrayBitInputStream(bytes.fromhex("ffffffff")), model)

    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.write_to(ByteArrayBitOutputStream(), [1.0], [0.0], 0.0, LatentHyperprior(1.0))
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.write_to(ByteArrayBitOutputStream(), [1.0], [0.0], 1.0, None)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.read_from(ByteArrayBitInputStream(b"\x00" * 16), None)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.read_from(ByteArrayBitInputStream(b"\x00" * 16), [0.0], None)
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.read_from_with_model(ByteArrayBitInputStream(b"\x00" * 16), [0.0], None)

    predictions = [1.0, -2.0, 0.5, 10.0]
    latents = [1.5, -2.5, 0.0, 8.5]
    output = ByteArrayBitOutputStream()
    LatentResidualCodec.write_to(output, latents, predictions, 0.5, LatentHyperprior(1.0))
    encoded = output.to_bytes()
    with pytest.raises(InvalidArgumentError):
        LatentResidualCodec.read_from(ByteArrayBitInputStream(encoded), [0.0, 0.0, 0.0])


def test_crc32_and_ft8_known_vectors() -> None:
    crc = Crc.crc32()
    assert (crc.width, crc.polynomial, crc.initial_value) == (32, 0x04C11DB7, 0xFFFFFFFF)
    assert crc.reflect_input is True and crc.reflect_output is True and crc.xor_out == 0xFFFFFFFF
    assert crc.compute(b"123456789") == 0xCBF43926
    assert crc.compute(b"") == 0
    for sample in (b"", b"123456789", b"compression primitives", bytes(257)):
        assert crc.compute(sample) == zlib.crc32(sample) & 0xFFFFFFFF
        assert crc.compute(sample, 0, len(sample)) == crc.compute(sample)
    assert crc.compute(b"xxcompressionxx", 2, 11) == zlib.crc32(b"compression") & 0xFFFFFFFF
    assert crc == Crc.of(32, 0x04C11DB7, 0xFFFFFFFF, True, True, 0xFFFFFFFF)
    assert crc != object()
    assert "Crc(" in repr(crc)

    ft8 = Crc.ft8()
    assert (ft8.width, ft8.polynomial, ft8.initial_value) == (14, 0x2757, 0)
    assert ft8.reflect_input is False and ft8.reflect_output is False and ft8.xor_out == 0
    data = bytes([0xAB, 0x3C])
    assert ft8.compute(data) == 16178
    assert ft8.compute(data) == Crc.of(14, 0x6757, 0, False, False, 0).compute(data)
    assert ft8.compute_bits(data, 16) == ft8.compute(data)
    aligned = bytes([0x12, 0x34, 0xFE, 0x7B])
    assert ft8.compute_bits(aligned, 32) == ft8.compute(aligned)
    payload = bytes((index * 37 + 11) & 0xFF for index in range(12))
    assert ft8.compute_bits(payload, 77) == 3398
    assert ft8.compute_bits(payload, 82) == 4811
    assert ft8.compute(b"") == 0


def test_crc_validation_errors() -> None:
    for args in (
        (0, 1, 0, False, False, 0),
        (33, 1, 0, False, False, 0),
        (14, -1, 0, False, False, 0),
        (14, 0x8000, 0, False, False, 0),
        (14, 0, 0, False, False, 0),
        (14, 0x6757, 0x4000, False, False, 0),
        (14, 0x6757, 0, False, False, 0x4000),
    ):
        with pytest.raises(InvalidArgumentError):
            Crc.of(*args)
    crc = Crc.ft8()
    with pytest.raises(InvalidArgumentError):
        crc.compute(None)
    with pytest.raises(IndexOutOfBoundsError):
        crc.compute(b"\x00\x00", -1, 1)
    with pytest.raises(IndexOutOfBoundsError):
        crc.compute(b"\x00\x00", 0, -1)
    with pytest.raises(IndexOutOfBoundsError):
        crc.compute(b"\x00\x00", 1, 2)
    with pytest.raises(IndexOutOfBoundsError):
        crc.compute(b"\x00\x00", 3)
    with pytest.raises(InvalidArgumentError):
        crc.compute_bits(None, 1)
    with pytest.raises(InvalidArgumentError):
        crc.compute_bits(b"\x00", -1)
    with pytest.raises(InvalidArgumentError):
        crc.compute_bits(b"\x00", 9)


def test_sha256_known_vectors_ranges_and_streaming() -> None:
    assert Sha256.DIGEST_BYTES == 32
    assert Sha256.hex(Sha256.digest(b"")) == ("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert Sha256.hex(Sha256.digest(b"abc")) == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    long_message = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
    assert Sha256.hex(Sha256.digest(long_message)) == (
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    )
    for length in (0, 55, 56, 63, 64, 65, 127, 128):
        data = bytes((index * 31 + 7) & 0xFF for index in range(length))
        expected = hashlib.sha256(data).digest()
        assert Sha256.digest(data) == expected
        assert Sha256.digest(bytearray(data)) == expected
        assert Sha256.digest(memoryview(data)) == expected

    input_data = b"range based sha-256"
    digest = Sha256.digest(input_data)
    assert Sha256.matches(digest, Sha256.digest_range(input_data, 0, len(input_data)))
    assert Sha256.matches(digest, Sha256.digest(input_data, 0, len(input_data)))
    wrong = bytearray(digest)
    wrong[0] ^= 0x01
    assert not Sha256.matches(bytes(wrong), digest)
    assert not Sha256.matches(b"short", digest)
    assert Sha256.hex(bytearray(digest)) == digest.hex()

    stream_data = bytes((index * 13 + 7) & 0xFF for index in range(9000))
    assert Sha256.digest(stream_data) == Sha256.digest_stream(ByteArrayBitInputStream(stream_data), len(stream_data))
    assert Sha256.digest(ByteArrayBitInputStream(stream_data), len(stream_data)) == Sha256.digest(stream_data)
    assert Sha256.digest(ByteArrayBitInputStream(b""), 0) == Sha256.digest(b"")
    assert Sha256.digest(ByteArrayBitInputStream(b""), length=0) == Sha256.digest(b"")
    sliced = bytearray(b"xxabcyy")[2:5]
    assert Sha256.digest(sliced) == Sha256.digest(b"abc")


def test_sha256_validation_errors() -> None:
    with pytest.raises(InvalidArgumentError):
        Sha256.digest(None)
    for args in ((-1, 1), (0, -1), (1, 2)):
        with pytest.raises(IndexOutOfBoundsError):
            Sha256.digest_range(b"\x00\x00", args[0], args[1])
    with pytest.raises(IndexOutOfBoundsError):
        Sha256.digest_range(b"\x00\x00", 5, 0)
    with pytest.raises(IndexOutOfBoundsError):
        Sha256.digest(b"\x00\x00", 3)
    with pytest.raises(InvalidArgumentError):
        Sha256.hex(None)
    with pytest.raises(InvalidArgumentError):
        Sha256.matches(None, b"\x00" * 32)
    with pytest.raises(InvalidArgumentError):
        Sha256.matches(b"\x00" * 32, None)
    with pytest.raises(InvalidArgumentError):
        Sha256.digest_stream(None, 0)
    with pytest.raises(InvalidArgumentError):
        Sha256.digest_stream(ByteArrayBitInputStream(b"\x00"), -1)
    with pytest.raises(InvalidArgumentError):
        Sha256.digest_stream(ByteArrayBitInputStream(b"\x00"), 2)
    with pytest.raises(InvalidArgumentError):
        Sha256.digest(ByteArrayBitInputStream(b"\x00"), 2)


def test_chained_bit_stream_codec() -> None:
    samples = [
        b"",
        b"\x2a",
        b"\x00\x00\x00\x00",
        bytes(1 if index % 9 == 0 else 0 for index in range(257)),
        bytes(range(256)),
    ]
    zero = ChainedBitStreamCodec(CopyCodec())
    assert zero.stage_count == 0 and len(zero) == 0
    for data in samples:
        assert decode(zero, encode(zero, data), len(data)) == data

    chain = ChainedBitStreamCodec(CopyCodec(), [XorTransform(0x5A), AddTransform(3)])
    assert chain.stage_count == 2
    for data in samples:
        assert decode(chain, encode(chain, data), len(data)) == data

    varargs = ChainedBitStreamCodec(CopyCodec(), XorTransform(0x5A), AddTransform(3))
    assert encode(varargs, b"transform") == encode(chain, b"transform")
    single = ChainedBitStreamCodec(CopyCodec(), XorTransform(0x11))
    assert single.stage_count == 1
    assert decode(single, encode(single, b"hello"), 5) == b"hello"
    assert single.terminal.__class__ is CopyCodec

    with pytest.raises(InvalidArgumentError):
        ChainedBitStreamCodec(None)
    with pytest.raises(InvalidArgumentError):
        ChainedBitStreamCodec(CopyCodec(), None)
    with pytest.raises(InvalidArgumentError):
        ChainedBitStreamCodec(CopyCodec(), [XorTransform(1), None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        ChainedBitStreamCodec(CopyCodec(), [], XorTransform(1))
    with pytest.raises(InvalidArgumentError):
        chain.encode_to(None, ByteArrayBitInputStream(b""), 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        chain.encode_to(ByteArrayBitOutputStream(), None, 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        chain.decode_from(None, ByteArrayBitOutputStream(), 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        chain.decode_from(ByteArrayBitInputStream(b""), None, 0)  # type: ignore[arg-type]


def test_transform_graph_codec() -> None:
    first = Node("xor-5a", XorTransform(0x5A))
    second = Node("xor-11", XorTransform(0x11))
    encoder = TransformGraphCodec(CopyCodec(), [first, second])
    decoder = TransformGraphCodec(CopyCodec(), [second, first])
    assert TransformGraphCodec.Node is Node
    assert encoder.node_count == 2 and len(encoder) == 2
    samples = [b"", b"\x09", b"\x00\x00\x00\x00\x00", b"\x01\x02\x03\x04\x05\x01\x02\x03\x04\x05"]
    for data in samples:
        assert decode(decoder, encode(encoder, data), len(data)) == data
    encoded = encode(encoder, b"\x01\x02")
    expected_header = "4447504801000200010006786f722d35610006786f722d313100000001"
    assert encoded[: len(bytes.fromhex(expected_header))].hex() == expected_header

    zero = TransformGraphCodec(CopyCodec(), [])
    assert zero.node_count == 0
    zero_encoded = encode(zero, b"\x01\x02\x03\x02\x01")
    assert zero_encoded[:9].hex() == "444750480100000000"
    assert decode(zero, zero_encoded, 5) == b"\x01\x02\x03\x02\x01"

    a = Node("a", XorTransform(1))
    b = Node("b", XorTransform(2))
    graph = TransformGraphCodec(CopyCodec(), [a, b])
    unknown = TransformGraphCodec(CopyCodec(), [a])
    encoded = encode(graph, b"\x04\x04\x04\x04")
    with pytest.raises(InvalidArgumentError):
        decode(unknown, encoded, 4)
    bad_magic = bytearray(encoded)
    bad_magic[0] ^= 1
    with pytest.raises(InvalidArgumentError):
        decode(graph, bytes(bad_magic), 4)
    bad_version = bytearray(encoded)
    bad_version[4] = 2
    with pytest.raises(InvalidArgumentError):
        decode(graph, bytes(bad_version), 4)
    for malformed in (
        encoded[:3],
        bytes.fromhex("44475048010000010000"),
        bytes.fromhex("44475048010000010001000000010000"),
        bytes.fromhex("44475048010002000100016100016100000001"),
        bytes.fromhex("444750480100020001000161000162000000000000000001"),
    ):
        with pytest.raises(InvalidArgumentError):
            decode(graph, malformed, 4)

    with pytest.raises(InvalidArgumentError):
        TransformGraphCodec(None, [a])
    with pytest.raises(InvalidArgumentError):
        TransformGraphCodec(CopyCodec(), None)
    with pytest.raises(InvalidArgumentError):
        TransformGraphCodec(CopyCodec(), [a, None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        TransformGraphCodec(CopyCodec(), [a, a])
    with pytest.raises(InvalidArgumentError):
        Node(None, XorTransform(1))  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Node("", XorTransform(1))
    with pytest.raises(InvalidArgumentError):
        Node("a", None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Node("a" * 65536, XorTransform(1))
    with pytest.raises(InvalidArgumentError):
        graph.encode_to(None, ByteArrayBitInputStream(b""), 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        graph.encode_to(ByteArrayBitOutputStream(), None, 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        graph.decode_from(None, ByteArrayBitOutputStream(), 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        graph.decode_from(ByteArrayBitInputStream(b""), None, 0)  # type: ignore[arg-type]


def test_seekable_chunk_codec_roundtrip_and_wire() -> None:
    codec = SeekableChunkCodec(CopyCodec())
    skewed = bytes(3 if index % 11 == 0 else 0 for index in range(129))
    uniform = bytes(index & 0xFF for index in range(90))
    for data in (b"", b"\x4d", skewed, uniform):
        for chunk_size in (1, 7, 64, 1000):
            container = codec.encode(data, chunk_size)
            expected_count = 0 if not data else (len(data) + chunk_size - 1) // chunk_size
            assert codec.chunk_count(container) == expected_count
            assert codec.chunk_size(container) == chunk_size
            assert codec.total_length(container) == len(data)
            assert codec.decode(container) == data
            for index in range(expected_count):
                begin = index * chunk_size
                assert codec.decode_chunk(container, index) == data[begin : min(len(data), begin + chunk_size)]

    assert codec.encode(b"hello world", 4).hex() == (
        "44434b31010000000400000003000000000000000b0000000000000000"
        "00000000000000040000000000000008000000000000000b68656c6c6f20776f726c64"
    )
    assert codec.encode(b"", 8).hex() == ("44434b3101000000080000000000000000000000000000000000000000")
    hint = SeekableChunkCodec.Hint(3, 2)
    assert hint == SeekableChunkHint(3, 2)
    assert str(hint) == "SeekableChunkCodec.Hint{totalLength=3, chunkSize=2}"
    assert hash(hint) == hash(SeekableChunkHint(3, 2))
    with pytest.raises(InvalidArgumentError):
        SeekableChunkHint(-1, 4)
    with pytest.raises(InvalidArgumentError):
        SeekableChunkHint(4, 0)


def test_seekable_chunk_codec_streaming_and_validation() -> None:
    codec = SeekableChunkCodec(CopyCodec())
    data = b"streamed independent chunks 0123456789"
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(data), SeekableChunkCodec.Hint(len(data), 5))
    container = output.to_bytes()
    assert container == codec.encode(data, 5)

    decoded = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(container), decoded, None)
    assert decoded.to_bytes() == data
    decoded = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(container), decoded, SeekableChunkCodec.Hint(len(data), 5))
    assert decoded.to_bytes() == data
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(
            ByteArrayBitInputStream(container),
            ByteArrayBitOutputStream(),
            SeekableChunkCodec.Hint(len(data), 6),
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(ByteArrayBitOutputStream(), ByteArrayBitInputStream(b""), None)
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            ByteArrayBitOutputStream(),
            ByteArrayBitInputStream(b""),
            SeekableChunkCodec.Hint(1 << 31, 4),
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            ByteArrayBitOutputStream(),
            ByteArrayBitInputStream(b"abc"),
            SeekableChunkCodec.Hint(5, 2),
        )
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(ByteArrayBitInputStream(b"abc"), ByteArrayBitOutputStream(), None)

    empty = codec.encode(b"", 8)
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(b""), SeekableChunkCodec.Hint(0, 8))
    assert output.to_bytes() == empty
    decoded = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(empty), decoded, None)
    assert decoded.to_bytes() == b""


def test_seekable_chunk_codec_parallel_and_corruption() -> None:
    codec = SeekableChunkCodec(CopyCodec())
    data = bytes(((index * 31) ^ (index >> 2)) & 0xFF for index in range(300))
    sequential = codec.encode(data, 17)
    with ThreadPoolExecutor(max_workers=4) as executor:
        parallel = codec.encode(data, 17, executor)
        assert parallel == sequential
        assert codec.decode(parallel, executor) == data
    assert codec.decode(parallel) == data

    container = codec.encode(b"corruption checks", 4)
    for index, value in ((0, container[0] ^ 1), (4, 2)):
        corrupted = bytearray(container)
        corrupted[index] = value
        with pytest.raises(InvalidArgumentError):
            codec.decode(bytes(corrupted))
    zero_chunk_size = bytearray(container)
    zero_chunk_size[5:9] = b"\x00\x00\x00\x00"
    with pytest.raises(InvalidArgumentError):
        codec.decode(bytes(zero_chunk_size))
    for bad in (container[:3], container[:-1], container + b"\x00"):
        with pytest.raises(InvalidArgumentError):
            codec.decode(bad)
    with pytest.raises(IndexOutOfBoundsError):
        codec.decode_chunk(container, -1)
    with pytest.raises(IndexOutOfBoundsError):
        codec.decode_chunk(container, codec.chunk_count(container))

    with pytest.raises(InvalidArgumentError):
        SeekableChunkCodec(None)
    with pytest.raises(InvalidArgumentError):
        codec.encode(None, 4)
    with pytest.raises(InvalidArgumentError):
        codec.encode(b"", 0)
    with pytest.raises(InvalidArgumentError):
        codec.decode(None)
    with pytest.raises(InvalidArgumentError):
        codec.decode_chunk(None, 0)
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(ByteArrayBitInputStream(container[:-1]), ByteArrayBitOutputStream(), None)


def test_package_exports() -> None:
    import dcp.entities.entropy as entropy
    from dcp.entities.bit import BitStreamCodec as ExportedBitStreamCodec

    assert entropy.AdaptiveFrequencyModel is AdaptiveFrequencyModel
    assert entropy.LatentResidualCodec is LatentResidualCodec
    assert ExportedBitStreamCodec is BitStreamCodec
    assert Bit is not None and BitBuffer is not None and ProgressiveHint is not None
    if importlib.util.find_spec("dcp.entities.entropy.entropy_util") is not None:
        from dcp.entities.entropy.entropy_util import EntropyUtil

        assert entropy.EntropyUtil is EntropyUtil
    else:
        with pytest.raises(AttributeError):
            entropy.__getattr__("MissingName")
