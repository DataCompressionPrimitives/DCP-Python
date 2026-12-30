"""Tests for statistical and contextual compression codecs."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, cast

import pytest

from dcp.entities.bit import (
    Bit,
    BitStreamCodec,
    BitStreamCodecSupport,
    BufferingBitStreamCodec,
)
from dcp.entities.codes.statistical import (
    AcbCodec,
    AdaptiveHuffmanCodec,
    AnsCodec,
    ArithmeticCodec,
    BurrowsWheelerCodec,
    BurrowsWheelerResult,
    BwtResult,
    CabacCodec,
    CanonicalHuffman,
    CanonicalHuffmanCodec,
    CtwCodec,
    DmcCodec,
    Hint,
    HuffmanCodec,
    InterleavedAnsCodec,
    NgramCodec,
    Node,
    PpmCodec,
    PrefixCodecSupport,
    PrefixNode,
    RangeCodec,
    ShannonFanoCodec,
    SpreadMode,
    TansCodec,
    TansSpreadMode,
    TokenArithmeticCodec,
    TokenArithmeticHint,
    TokenDistribution,
    TunstallCodec,
)
from dcp.errors import DcpError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

_SAMPLE = b"banana banana"
_SMALL = bytes([0, 1, 2, 0, 1, 0, 255])
_TEXT = (
    b"Data compression primitives make large data systems practical. "
    b"Data compression primitives are reusable and readable. "
    b"aaaaaaaaaaaaaaaabbbbbbbbccccddeefg"
)
_TUNSTALL_SAMPLE_HEX = "080005002061626ec00208004100080c26237188dc628004061311ba0010400208004061311b8c46e314002030988dd8004100080c26237188dd000820010184c46e311bb00080c262374002030988dd0008200104002030988dc62374002030988dd00080c26237400208004061311b8c46e8004100080c2623718a0010184c46e8004100080c2623718a0010184c46e80041000820010184c46e314002030988dd00080c26237400208004061311b8c46e80041000820010184c46e314002030988dd00080c26237400208004061311b8c500080c2623760010184c46e8004061311ba0010400208004061311b8c500080c262374002030988dd000820010184c46e311ba00104002030988dc628004061311ba0010400208004061311b8c46e8004061311ba0010184c46e9fbf9fbe0"
_TUNSTALL_SMALL_HEX = "080004000102fffc0001013fe0000809fe027fe0000809fe01013fe0000809ff0000404ffe0000809fe01013fe0000809fe027fe0000809fe01013ff0000404ff00809ffe0000809fe01013fe0000809fe027fe0000809ff0000404ff013fe0000809ff0000404ffe0000809fe01013fe0000809ff0000404ff80002027ff0000404ff00809ff0000404ff80002027fbffe0000809fe01013fe0000809fe027fe0000809ff0000404ff013fe0000809ff0000404ffe0000809ff0000404ff013ff0000404ff00809ff0000404ff80002027fe0000809ff0000404ff013ff0000404ff80002027f809ffe0000809fe01013fe0000809fe027fe0000809ff0000404ff013fe0000809ff0000404fff0000404ff00809ff0000404ff013ff0000404ff80002027f809ff0000404ff80002027fa5c88"
_TOKEN_SAMPLE_HEX = "62616e616e612062616e616e614000000000"


def _encode_stream(codec: BitStreamCodec[Optional[int]], data: bytes, hint: Optional[int]) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(data), hint)
    return output.to_bytes()


def _decode_stream(codec: BitStreamCodec[Optional[int]], encoded: bytes, hint: Optional[int]) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(encoded), output, hint)
    return output.to_bytes()


def _roundtrip(codec: BitStreamCodec[Optional[int]], data: bytes) -> bytes:
    return _decode_stream(codec, _encode_stream(codec, data, len(data)), len(data))


class _UniformDistribution:
    def probability(self, position: int, token: int) -> float:
        return 1.0


class _ConstantDistribution:
    def __init__(self, probability: float) -> None:
        self._probability = probability

    def probability(self, position: int, token: int) -> float:
        return self._probability


class _TableDistribution:
    def __init__(self, table: Sequence[Sequence[float]]) -> None:
        self._table = table

    def probability(self, position: int, token: int) -> float:
        return self._table[position][token]


def test_wire_vectors_sample_text_match_java() -> None:
    expected = [
        (HuffmanCodec(), "98710188dd5b4ad8"),
        (ShannonFanoCodec(), "9866e98841927c90"),
        (CanonicalHuffmanCodec(), "000000046100016e0002200003620003e93748"),
        (AdaptiveHuffmanCodec(), "62616c000800f03002000800"),
        (TunstallCodec(), _TUNSTALL_SAMPLE_HEX),
        (ArithmeticCodec(), "62610e7346a755f3f559906000000000"),
        (RangeCodec(), "62610dafcd274e434e5371a8c0ea00000000"),
        (AnsCodec(), "000420013b6107636202766e04ec305d397695b8"),
        (InterleavedAnsCodec(), "000420013b6107636202766e04ec11bc1920015d1302789e"),
        (TansCodec(), "000420013b6107636202766e04ec832bf15f80"),
        (TansCodec(SpreadMode.CONTIGUOUS), "000420013b6107636202766e04eca8d9eeb400"),
        (AcbCodec(), "31184dc61371844062309b8c34"),
        (CabacCodec(), "6264eb280697cc0000000000"),
        (DmcCodec(), "6c741dd2afd93be86173e5378e2000000000"),
        (CtwCodec(), "0871400bade0d62744f339c000000000"),
        (PpmCodec(), "62b0db829a19e000000000"),
        (NgramCodec(), "0462616e616e612062616e616e5400000000"),
        (BurrowsWheelerCodec(), "00000007616e6e6e6e6262612061616161"),
    ]
    for codec, expected_hex in expected:
        encoded = _encode_stream(codec, _SAMPLE, len(_SAMPLE))
        assert encoded.hex() == expected_hex, type(codec).__name__
        assert _decode_stream(codec, encoded, len(_SAMPLE)) == _SAMPLE, type(codec).__name__

    token_hint = TokenArithmeticHint(len(_SAMPLE), 256, _UniformDistribution())
    token_codec = TokenArithmeticCodec()
    token_encoded = token_codec.encode(_SAMPLE, token_hint)
    assert token_encoded.hex() == _TOKEN_SAMPLE_HEX
    assert token_codec.decode(token_encoded, token_hint) == _SAMPLE


def test_wire_vectors_small_bytes_match_java() -> None:
    expected = [
        (HuffmanCodec(), "80201809feb270"),
        (CanonicalHuffmanCodec(), "00000004000001010002020003ff00035938"),
        (TunstallCodec(), _TUNSTALL_SMALL_HEX),
        (ArithmeticCodec(), "000201f61f94c800000000"),
        (RangeCodec(), "000201f619d0bb3a970000000000"),
        (AnsCodec(), "00040006dc010492020249ff02490ee4f19934"),
        (TansCodec(), "00040006dc010492020249ff0249d981d0"),
        (AcbCodec(), "00004040000801fe"),
        (CabacCodec(), "000aa81b740000000000"),
        (DmcCodec(), "0f87e8f9dc1000000000"),
        (CtwCodec(), "082449aa98c000000000"),
        (PpmCodec(), "0080c084554c00000000"),
        (NgramCodec(), "04000102000100ff4000000000"),
        (BurrowsWheelerCodec(), "0000000102ff0100000100"),
    ]
    for codec, expected_hex in expected:
        encoded = _encode_stream(codec, _SMALL, len(_SMALL))
        assert encoded.hex() == expected_hex, type(codec).__name__
        assert _decode_stream(codec, encoded, len(_SMALL)) == _SMALL


def test_wire_vectors_empty_inputs_match_java() -> None:
    empty_expected = [
        (HuffmanCodec(), ""),
        (ShannonFanoCodec(), ""),
        (CanonicalHuffmanCodec(), ""),
        (AdaptiveHuffmanCodec(), ""),
        (TunstallCodec(), ""),
        (ArithmeticCodec(), ""),
        (RangeCodec(), ""),
        (AnsCodec(), ""),
        (InterleavedAnsCodec(), ""),
        (TansCodec(), ""),
        (AcbCodec(), ""),
        (CabacCodec(), ""),
        (DmcCodec(), ""),
        (CtwCodec(), ""),
        (PpmCodec(), "4000000000"),
        (NgramCodec(), "044000000000"),
        (BurrowsWheelerCodec(), "00000000"),
    ]
    for codec, expected_hex in empty_expected:
        encoded = _encode_stream(codec, b"", 0)
        assert encoded.hex() == expected_hex, type(codec).__name__
        assert _decode_stream(codec, encoded, 0) == b""
    empty_hint = TokenArithmeticHint(0, 4, _ConstantDistribution(1.0))
    assert TokenArithmeticCodec().encode(b"", empty_hint) == b""


def test_prefix_codecs_roundtrip_and_compression() -> None:
    single = b"A" * 1000
    for codec in (HuffmanCodec(), ShannonFanoCodec()):
        encoded = _encode_stream(codec, single, len(single))
        assert len(encoded) < len(single)
        assert _decode_stream(codec, encoded, len(single)) == single
        assert _roundtrip(codec, _TEXT) == _TEXT
        assert len(_encode_stream(codec, _TEXT, len(_TEXT))) < len(_TEXT)
        all_bytes = bytes(range(256)) * 3
        assert _roundtrip(codec, all_bytes) == all_bytes
        skewed = bytearray(3000)
        for index in range(30):
            skewed[index * 97] = index % 5 + 1
        assert _roundtrip(codec, bytes(skewed)) == bytes(skewed)

    canonical = CanonicalHuffmanCodec()
    for data in (b"", b"\x2a", _TEXT, bytes(range(256)), bytes(range(256)) * 3):
        assert _roundtrip(canonical, data) == data
    repeated = b"z" * 4000
    encoded = _encode_stream(canonical, repeated, len(repeated))
    assert len(encoded) < len(repeated) // 5
    assert _decode_stream(canonical, encoded, len(repeated)) == repeated

    adaptive = AdaptiveHuffmanCodec()
    adaptive_input = bytearray(b"A" * 400)
    for index in range(8):
        adaptive_input[index * 47] = ord("B") + index % 3
    adaptive_bytes = bytes(adaptive_input)
    adaptive_encoded = _encode_stream(adaptive, adaptive_bytes, len(adaptive_bytes))
    assert len(adaptive_encoded) < len(adaptive_bytes) // 2
    assert _decode_stream(adaptive, adaptive_encoded, len(adaptive_bytes)) == adaptive_bytes
    assert _roundtrip(adaptive, b"") == b""


def test_canonical_huffman_table_api_and_errors() -> None:
    table = CanonicalHuffman.build([1, 2, 3], [5, 1, 1], 16)
    assert len(table) == 3
    assert table.symbol_count == 3
    assert table.code_length(1) <= table.code_length(2)
    assert table.code_length(2) == table.code_length(3)
    assert table.maximum_length <= 16
    assert len(table.symbols) == 3 and len(table.lengths) == 3 and len(table.codes) == 3
    assert table.symbol_at(0) == table.symbols[0]
    assert table.length_at(0) == table.lengths[0]
    output = ByteArrayBitOutputStream()
    table.write_symbol(output, 2)
    output.flush_bits()
    assert table.read_symbol(ByteArrayBitInputStream(output.to_bytes())) == 2
    with pytest.raises(InvalidArgumentError):
        table.code_length(99)
    with pytest.raises(InvalidArgumentError):
        table.write_symbol(output, 99)

    single = CanonicalHuffman.from_code_lengths([0], [1])
    with pytest.raises(InvalidArgumentError):
        single.read_symbol(ByteArrayBitInputStream(b"\x80"))

    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.build([], [], 16)
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.build([1, 2], [1, 1, 1], 16)
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.build([1], [1], 0)
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.build([1], [1], 63)
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.build([1], [0], 16)
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.build([1, 1], [1, 1], 16)
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.from_code_lengths([], [])
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.from_code_lengths([1, 2], [1])
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.from_code_lengths([1, 2], [0, 1])
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.from_code_lengths([1, 2], [1, 63])
    with pytest.raises(InvalidArgumentError):
        CanonicalHuffman.from_code_lengths([1, 2, 3], [1, 1, 1])


def test_prefix_support_validation_and_deep_tree() -> None:
    output = ByteArrayBitOutputStream()
    with pytest.raises(InvalidArgumentError):
        PrefixCodecSupport.encode_payload(output, b"x", None)
    with pytest.raises(InvalidArgumentError):
        PrefixCodecSupport.encode_payload(output, b"B", PrefixNode.leaf(ord("A"), 1))
    assert Node is PrefixNode
    deep: PrefixNode = PrefixNode.leaf(0, 1)
    for index in range(257):
        deep = PrefixNode.internal(deep, PrefixNode.leaf((index % 255) + 1, 1))
    with pytest.raises(InvalidArgumentError):
        PrefixCodecSupport.encode_payload(output, b"\x00", deep)


def test_prefix_codec_hint_errors_and_buffering() -> None:
    for codec, name in (
        (HuffmanCodec(), "HuffmanCodec"),
        (ShannonFanoCodec(), "ShannonFanoCodec"),
        (CanonicalHuffmanCodec(), "Canonical Huffman"),
    ):
        assert isinstance(codec, BufferingBitStreamCodec)
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", None)
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", -1)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", None)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", -1)
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", (1 << 31))
        assert name

    assert not isinstance(AdaptiveHuffmanCodec(), BufferingBitStreamCodec)
    adaptive = AdaptiveHuffmanCodec()
    with pytest.raises(InvalidArgumentError):
        _encode_stream(adaptive, b"", None)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(adaptive, b"", -1)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(adaptive, b"", None)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(adaptive, b"", -1)


def test_tunstall_roundtrip_options_and_errors() -> None:
    single = b"A" * 2000
    encoded = _encode_stream(TunstallCodec(8), single, len(single))
    assert len(encoded) < len(single)
    assert _decode_stream(TunstallCodec(), encoded, len(single)) == single

    text = b"Data compression primitives: Tunstall coding builds a phrase dictionary. "
    for code_bits in (8, 9, 10):
        codec = TunstallCodec(code_bits)
        assert codec.code_bits == code_bits
        assert _roundtrip(codec, text) == text

    all_bytes = bytes(range(256)) * 2
    assert _roundtrip(TunstallCodec(8), all_bytes) == all_bytes
    assert _roundtrip(TunstallCodec(), b"") == b""
    assert isinstance(TunstallCodec(), BufferingBitStreamCodec)

    with pytest.raises(InvalidArgumentError):
        TunstallCodec(0)
    with pytest.raises(InvalidArgumentError):
        TunstallCodec(17)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(TunstallCodec(1), bytes([0, 1, 2, 3]), 4)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(TunstallCodec(), b"", None)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(TunstallCodec(), b"", -1)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(TunstallCodec(), b"", (1 << 31))
    with pytest.raises(InvalidArgumentError):
        _decode_stream(TunstallCodec(), b"", None)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(TunstallCodec(), b"", -1)
    with pytest.raises(DcpError):
        _decode_stream(TunstallCodec(), bytes([1]), 1)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(TunstallCodec(), bytes([0, 0, 0, 0]), 1)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(TunstallCodec(), bytes([8, 0, 0]), 1)


def test_arithmetic_and_range_roundtrip_and_errors() -> None:
    inputs = [
        b"Hello, arithmetic coding!",
        b"a" * 68,
        b"abracadabra abracadabra abracadabra",
        bytes(range(256)) * 2,
        bytes((index * 31 + 7) & 0xFF for index in range(500)),
    ]
    for codec in (ArithmeticCodec(), RangeCodec()):
        for data in inputs:
            assert _roundtrip(codec, data) == data
        assert _roundtrip(codec, b"") == b""
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", None)
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", -1)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", None)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", -1)
        with pytest.raises(DcpError):
            _decode_stream(codec, b"", 1)

    skewed = bytearray(b"A" * 4000)
    for index in range(20):
        skewed[index * 199] = ord("B") + index % 3
    skewed_bytes = bytes(skewed)
    for codec in (ArithmeticCodec(), RangeCodec()):
        encoded = _encode_stream(codec, skewed_bytes, len(skewed_bytes))
        assert len(encoded) < len(skewed_bytes) // 5
        assert _decode_stream(codec, encoded, len(skewed_bytes)) == skewed_bytes
    assert _roundtrip(ArithmeticCodec(), b"\x00" * 2000) == b"\x00" * 2000
    assert _roundtrip(RangeCodec(), b"\x07" * 5000) == b"\x07" * 5000
    assert not isinstance(RangeCodec(), BufferingBitStreamCodec)


def test_ans_and_interleaved_roundtrip_and_malformed() -> None:
    inputs = [
        b"",
        b"\x00",
        b"Hello, range and ANS coding!",
        b"abracadabra abracadabra abracadabra",
        bytes(range(256)) * 2,
        bytes((index * 17 + 3) & 0xFF for index in range(600)),
    ]
    codecs: List[BitStreamCodec[Optional[int]]] = [
        AnsCodec(),
        InterleavedAnsCodec(),
        InterleavedAnsCodec(1),
        InterleavedAnsCodec(4),
        InterleavedAnsCodec(8),
    ]
    assert cast(InterleavedAnsCodec, codecs[1]).lanes == 2
    for codec in codecs:
        for data in inputs:
            assert _roundtrip(codec, data) == data, type(codec).__name__
        assert isinstance(codec, BufferingBitStreamCodec)

    long_zero = b"\x00" * 5000
    ans_encoded = _encode_stream(AnsCodec(), long_zero, len(long_zero))
    assert len(ans_encoded) < 20
    assert _decode_stream(AnsCodec(), ans_encoded, len(long_zero)) == long_zero

    skewed = bytes(range(256)) + b"a" * 3100
    assert _roundtrip(AnsCodec(), skewed) == skewed
    assert _roundtrip(InterleavedAnsCodec(2), skewed) == skewed

    with pytest.raises(InvalidArgumentError):
        InterleavedAnsCodec(0)
    with pytest.raises(InvalidArgumentError):
        InterleavedAnsCodec(9)
    for codec in (AnsCodec(), InterleavedAnsCodec()):
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", None)
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", -1)
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", (1 << 31))
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", None)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", -1)
        for malformed in (
            b"",
            b"\x00",
            b"\x00\x01\x41",
        ):
            with pytest.raises(DcpError):
                _decode_stream(codec, malformed, 1)
        for malformed in (
            b"\x00\x00",
            b"\x01\x01",
            bytes([0, 1, 65, 0, 0]),
            bytes([0, 1, 65, 0x10, 1]),
            bytes([0, 1, 65, 0, 1]),
            bytes([0, 1, 65, 0x10, 0]) + b"\x00" * 8,
        ):
            with pytest.raises(InvalidArgumentError):
                _decode_stream(codec, malformed, 1)
        sample = b"hello hello hello"
        encoded = _encode_stream(codec, sample, len(sample))
        with pytest.raises(DcpError):
            _decode_stream(codec, encoded[:-1], len(sample))


def test_tans_modes_and_validation() -> None:
    skewed = bytes(3 if index % 7 == 0 else (11 if index % 97 == 0 else 0) for index in range(600))
    uniform = bytes(index & 0xFF for index in range(512))
    samples = [b"", b"\x2a", b"\x07\x07\x07\x07", skewed, uniform, bytes(range(256))]
    for mode in (SpreadMode.FAST, SpreadMode.CONTIGUOUS, TansSpreadMode.FAST):
        codec = TansCodec(mode)
        assert codec.spread_mode is mode
        assert TansCodec.SpreadMode.CONTIGUOUS is SpreadMode.CONTIGUOUS
        assert isinstance(codec, BufferingBitStreamCodec)
        for data in samples:
            assert _roundtrip(codec, data) == data

    repeated = b"A" * 3000
    encoded = _encode_stream(TansCodec(), repeated, len(repeated))
    assert len(encoded) < len(repeated) // 5
    assert _decode_stream(TansCodec(), encoded, len(repeated)) == repeated

    with pytest.raises(InvalidArgumentError):
        TansCodec(cast(Any, None))
    codec = TansCodec()
    for hint in (None, -1):
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", hint)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", hint)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(codec, b"", (1 << 31))
    stream = _encode_stream(codec, b"tabled ANS streaming test input", 31)
    with pytest.raises(DcpError):
        _decode_stream(codec, stream[:1], 31)
    corrupted = bytearray(stream)
    corrupted[0] = 0x7F
    corrupted[1] = 0xFF
    with pytest.raises(InvalidArgumentError):
        _decode_stream(codec, bytes(corrupted), 31)
    with pytest.raises(DcpError):
        _decode_stream(codec, bytes([0, 1, 65, 0x10, 0]), 1)
    for malformed in (
        bytes([0, 2, 0, 8, 0, 0, 8, 0]),
        bytes([0, 1, 65, 0x10, 1]),
        bytes([0, 1, 65, 0, 1]),
    ):
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, malformed, 1)


def test_contextual_codecs_roundtrip_and_compression() -> None:
    pattern = bytes((index * 17 + 3) & 0xFF for index in range(300))
    skewed = bytearray(b"a" * 500)
    for index in range(20):
        skewed[index * 23] = ord("b") + index % 4
    inputs = [
        b"Contextual coding: CABAC, BWT, ACB, DMC, CTW and PPM!",
        b"abracadabra abracadabra abracadabra",
        b"",
        b"\x2a",
        bytes(range(256)),
        pattern,
        bytes(skewed),
    ]
    for codec in (
        AcbCodec(),
        CabacCodec(),
        DmcCodec(),
        PpmCodec(),
        NgramCodec(),
        NgramCodec(2),
    ):
        for data in inputs:
            assert _roundtrip(codec, data) == data, type(codec).__name__

    for depth in (4, 8):
        ctw_codec = CtwCodec(depth)
        assert ctw_codec.depth == depth
        for data in inputs:
            encoded = _encode_stream(ctw_codec, data, len(data))
            assert _decode_stream(CtwCodec(), encoded, len(data)) == data

    ngram = NgramCodec(2)
    assert ngram.order == 2
    assert NgramCodec().order == 4

    cabac_input = bytearray(b"A" * 1500)
    for index in range(10):
        cabac_input[index * 137] = ord("B") + index % 3
    cabac_encoded = _encode_stream(CabacCodec(), bytes(cabac_input), len(cabac_input))
    assert len(cabac_encoded) < len(cabac_input) // 2

    acb_encoded = _encode_stream(AcbCodec(), b"x" * 1500, 1500)
    assert len(acb_encoded) < 1500 // 2

    dmc_encoded = _encode_stream(DmcCodec(), b"z" * 5000, 5000)
    assert len(dmc_encoded) < 5000 // 2

    ppm_text = (
        b"Data compression primitives: prediction by partial matching. "
        b"Prediction by partial matching uses contexts. "
        b"Contexts up to order five with escape method C. "
    )
    ppm_encoded = _encode_stream(PpmCodec(), ppm_text, len(ppm_text))
    assert len(ppm_encoded) < len(ppm_text)

    ctw_encoded = _encode_stream(CtwCodec(8), b"m" * 1200, 1200)
    assert len(ctw_encoded) < 600

    ngram_encoded = _encode_stream(NgramCodec(4), b"z" * 1500, 1500)
    assert len(ngram_encoded) < 750


def test_contextual_codec_validation_and_malformed() -> None:
    with pytest.raises(InvalidArgumentError):
        CtwCodec(0)
    with pytest.raises(InvalidArgumentError):
        CtwCodec(13)
    with pytest.raises(InvalidArgumentError):
        NgramCodec(0)
    with pytest.raises(InvalidArgumentError):
        NgramCodec(7)

    for codec in (AcbCodec(), CabacCodec(), DmcCodec(), CtwCodec(), PpmCodec(), NgramCodec()):
        for hint in (None, -1):
            with pytest.raises(InvalidArgumentError):
                _encode_stream(codec, b"", hint)
            with pytest.raises(InvalidArgumentError):
                _decode_stream(codec, b"", hint)

    with pytest.raises(InvalidArgumentError):
        _decode_stream(AcbCodec(), b"\x80", 1)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(CtwCodec(), bytes([0]), 1)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(CtwCodec(), bytes([13]), 1)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(NgramCodec(), bytes([0]), 0)
    with pytest.raises(InvalidArgumentError):
        _decode_stream(NgramCodec(), bytes([7]), 0)

    with pytest.raises(DcpError):
        _decode_stream(CabacCodec(), b"", 1)
    with pytest.raises(DcpError):
        _decode_stream(DmcCodec(), b"", 1)
    with pytest.raises(DcpError):
        _decode_stream(PpmCodec(), b"", 0)
    with pytest.raises(DcpError):
        _decode_stream(NgramCodec(), bytes([4]), 0)


def test_burrows_wheeler_vectors_roundtrip_and_errors() -> None:
    result = BurrowsWheelerCodec.forward(b"banana")
    assert isinstance(result, BwtResult)
    assert isinstance(result, BurrowsWheelerResult)
    assert result.last_column == b"nnbaaa"
    assert result.primary_index == 3
    assert BurrowsWheelerCodec.inverse(result.last_column, result.primary_index) == b"banana"
    assert BurrowsWheelerCodec.inverse(b"", 99) == b""
    with pytest.raises(InvalidArgumentError):
        BurrowsWheelerCodec.inverse(b"abc", 3)
    with pytest.raises(InvalidArgumentError):
        BurrowsWheelerCodec.inverse(b"abc", -1)
    with pytest.raises(InvalidArgumentError):
        BurrowsWheelerCodec.forward(cast(Any, None))
    with pytest.raises(InvalidArgumentError):
        BurrowsWheelerCodec.inverse(cast(Any, None), 0)

    codec = BurrowsWheelerCodec()
    assert isinstance(codec, BufferingBitStreamCodec)
    for data in (b"", b"\x2a", _TEXT, bytes(range(256)), b"a" * 200, b"banana"):
        assert _roundtrip(codec, data) == data
    for hint in (None, -1):
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", hint)
        with pytest.raises(InvalidArgumentError):
            _decode_stream(codec, b"", hint)
    with pytest.raises(InvalidArgumentError):
        _encode_stream(codec, b"", (1 << 31))
    with pytest.raises(InvalidArgumentError):
        _decode_stream(codec, b"", (1 << 31))


def test_token_arithmetic_models_and_errors() -> None:
    tokens = bytes([0, 1, 2, 3, 3, 3, 2, 0, 1, 3, 3, 0])
    assert Hint is TokenArithmeticHint
    assert TokenArithmeticCodec.Hint is TokenArithmeticHint
    assert isinstance(_UniformDistribution(), TokenDistribution)
    codec = TokenArithmeticCodec()

    uniform_rows = [[0.25] * 4 for _ in tokens]
    uniform_hint = TokenArithmeticHint(len(tokens), 4, _TableDistribution(uniform_rows))
    assert uniform_hint.token_count == len(tokens)
    assert uniform_hint.alphabet_size == 4
    uniform_encoded = codec.encode(tokens, uniform_hint)
    assert codec.decode(uniform_encoded, uniform_hint) == tokens

    skewed_rows = [[0.05, 0.05, 0.2, 0.7] for _ in tokens]
    skewed_hint = TokenArithmeticHint(len(tokens), 4, _TableDistribution(skewed_rows))
    skewed_encoded = codec.encode(tokens, skewed_hint)
    assert codec.decode(skewed_encoded, skewed_hint) == tokens

    adaptive_tokens = bytes([2, 0, 1, 2])
    adaptive_rows = [
        [0.0, 0.0, 1.0],
        [0.8, 0.2, 0.0],
        [0.1, 0.9, 0.0],
        [0.0, 0.0, 1.0],
    ]
    adaptive_hint = TokenArithmeticHint(4, 3, _TableDistribution(adaptive_rows))
    adaptive_encoded = codec.encode(adaptive_tokens, adaptive_hint)
    assert codec.decode(adaptive_encoded, adaptive_hint) == adaptive_tokens

    single = bytes([0, 0, 0, 0])
    single_hint = TokenArithmeticHint(len(single), 1, _ConstantDistribution(1.0))
    single_encoded = codec.encode(single, single_hint)
    assert codec.decode(single_encoded, single_hint) == single
    assert codec.encode(b"", TokenArithmeticHint(0, 4, _ConstantDistribution(1.0))) == b""
    assert codec.decode(b"", TokenArithmeticHint(0, 4, _ConstantDistribution(1.0))) == b""

    with pytest.raises(InvalidArgumentError):
        TokenArithmeticHint(-1, 4, _ConstantDistribution(1.0))
    with pytest.raises(InvalidArgumentError):
        TokenArithmeticHint(1, 0, _ConstantDistribution(1.0))
    with pytest.raises(InvalidArgumentError):
        TokenArithmeticHint(1, 257, _ConstantDistribution(1.0))
    with pytest.raises(InvalidArgumentError):
        TokenArithmeticHint(1, 4, cast(Any, None))
    with pytest.raises(InvalidArgumentError):
        codec.encode(b"\x00\x01", TokenArithmeticHint(2, 2, _ConstantDistribution(0.0)))
    with pytest.raises(InvalidArgumentError):
        codec.encode(
            b"\x00\x01",
            TokenArithmeticHint(2, 2, _TableDistribution([[1.0, 0.0], [1.0, 0.0]])),
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode(
            b"\x00\x01",
            TokenArithmeticHint(2, 2, _TableDistribution([[math.nan, 0.0], [1.0, 0.0]])),
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode(
            b"\x00\x01",
            TokenArithmeticHint(2, 2, _TableDistribution([[math.inf, 0.0], [1.0, 0.0]])),
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode(b"\x05", TokenArithmeticHint(1, 4, _UniformDistribution()))
    valid_hint = TokenArithmeticHint(2, 2, _TableDistribution([[0.5, 0.5], [0.5, 0.5]]))
    encoded = codec.encode(b"\x00\x01", valid_hint)
    with pytest.raises(DcpError):
        codec.decode(encoded[:1], valid_hint)
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            cast(Any, None), ByteArrayBitInputStream(b""), TokenArithmeticHint(0, 1, _UniformDistribution())
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            ByteArrayBitOutputStream(),
            cast(Any, None),
            TokenArithmeticHint(0, 1, _UniformDistribution()),
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            ByteArrayBitOutputStream(),
            ByteArrayBitInputStream(b""),
            cast(Any, None),
        )


def test_buffering_markers_and_long_hint_contract() -> None:
    buffering: List[BitStreamCodec[Optional[int]]] = [
        AnsCodec(),
        BurrowsWheelerCodec(),
        CanonicalHuffmanCodec(),
        HuffmanCodec(),
        InterleavedAnsCodec(),
        ShannonFanoCodec(),
        TansCodec(),
        TunstallCodec(),
    ]
    for codec in buffering:
        assert isinstance(codec, BufferingBitStreamCodec), type(codec).__name__
        assert isinstance(codec, BitStreamCodec), type(codec).__name__
        with pytest.raises(InvalidArgumentError):
            _encode_stream(codec, b"", (1 << 31))

    streaming = [
        AdaptiveHuffmanCodec(),
        AcbCodec(),
        ArithmeticCodec(),
        CabacCodec(),
        CtwCodec(),
        DmcCodec(),
        NgramCodec(),
        PpmCodec(),
        RangeCodec(),
    ]
    for codec in streaming:
        assert not isinstance(codec, BufferingBitStreamCodec), type(codec).__name__
        assert isinstance(codec, BitStreamCodec), type(codec).__name__

    assert BitStreamCodecSupport.checked_int_length(5, "Test") == 5
    for bad in (None, -1, (1 << 31)):
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.checked_int_length(bad, "Test")


def test_convenience_encode_decode_helpers() -> None:
    for codec in (HuffmanCodec(), CanonicalHuffmanCodec(), AnsCodec(), BurrowsWheelerCodec()):
        encoded = codec.encode(_SAMPLE)
        assert codec.decode(encoded, len(_SAMPLE)) == _SAMPLE
        partial = codec.encode(_SAMPLE, 5)
        assert codec.decode(partial, 5) == _SAMPLE[:5]
    with pytest.raises(InvalidArgumentError):
        HuffmanCodec().decode(HuffmanCodec().encode(_SAMPLE), None)


def test_prefix_node_and_helpers_imports() -> None:
    node = PrefixNode.internal(PrefixNode.leaf(ord("a"), 2), PrefixNode.leaf(ord("b"), 1))
    assert not node.is_leaf
    assert node.weight == 3
    assert node.min_symbol == ord("a")
    assert node.left is not None and node.right is not None
    assert PrefixCodecSupport.Node is PrefixNode
    assert BurrowsWheelerCodec.Result is BwtResult
    output = ByteArrayBitOutputStream()
    output.write_bit(Bit.TRUE)
    output.write_bit(Bit.FALSE)
    output.flush_bits()
    assert output.to_bytes() == b"\x80"
    stream_check: BitInputStream = ByteArrayBitInputStream(b"\x80")
    assert bool(stream_check.read_bit())
    stream_out: BitOutputStream = ByteArrayBitOutputStream()
    stream_out.write_bit(Bit.TRUE)
    stream_out.flush_bits()
    assert isinstance(stream_out, ByteArrayBitOutputStream)
