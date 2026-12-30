"""Tests for dictionary, columnar, transport and auxiliary codecs."""

from __future__ import annotations

import base64
import struct
from dataclasses import FrozenInstanceError

import pytest

from dcp.entities.bit import Bit, BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.codes.dictionary import (
    AlpCodec,
    BpeCodec,
    BrotliCodec,
    ByteStreamSplit,
    DcbCodec,
    DczCodec,
    DeltaCodec,
    DictionaryTransportSupport,
    FrameOfReference,
    FsstCodec,
    Lz77MatchFinder,
    LzCodec,
    LzwCodec,
    Match,
    MorseCodec,
    MoveToFrontCodec,
    RoaringBitmap,
    RunLengthCodec,
    SharedDictionaryHint,
    SmazCodec,
    SnappyCodec,
    StreamDeltaEncoder,
    VariableNameCodec,
    VaricodeCodec,
    ZstandardCodec,
)
from dcp.entities.integrity import Sha256
from dcp.entities.primitives import EliasGammaInteger
from dcp.errors import DcpError, InvalidArgumentError
from dcp.io.impl import (
    ByteArrayBitInputStream,
    ByteArrayBitOutputStream,
    MockBitOutputStream,
)

ByteCodec = BitStreamCodec[int | None]
LONG_MAX = (1 << 63) - 1
LONG_MIN = -(1 << 63)
INT_MAX = (1 << 31) - 1


def encode(codec: ByteCodec, data: bytes, hint: int | None) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(data), hint)
    return output.to_bytes()


def decode(codec: ByteCodec, encoded: bytes, hint: int | None) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(encoded), output, hint)
    return output.to_bytes()


def roundtrip(codec: ByteCodec, data: bytes) -> bytes:
    return decode(codec, encode(codec, data, len(data)), len(data))


def encode_dictionary(
    codec: BitStreamCodec[SharedDictionaryHint | None],
    data: bytes,
    hint: SharedDictionaryHint | None,
) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(data), hint)
    return output.to_bytes()


def decode_dictionary(
    codec: BitStreamCodec[SharedDictionaryHint | None],
    encoded: bytes,
    hint: SharedDictionaryHint | None,
) -> bytes:
    output = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(encoded), output, hint)
    return output.to_bytes()


def dictionary_inputs() -> list[bytes]:
    all_bytes = bytes(range(256))
    pattern = (b"abcde" * 410)[:2048]
    repeated = b"q" * 10000
    return [
        b"Dictionary encoding: BPE, n-gram, LZ, Snappy, Zstandard, Brotli.",
        b"abracadabra abracadabra abracadabra",
        b"",
        bytes([7]),
        all_bytes,
        pattern,
        repeated,
    ]


def test_buffering_marker_and_codec_inheritance() -> None:
    assert isinstance(LzCodec(), BitStreamCodec)
    buffering = [
        LzCodec(),
        LzwCodec(),
        BpeCodec(),
        SnappyCodec(),
        BrotliCodec(),
        FsstCodec(),
        SmazCodec(),
        VariableNameCodec(),
        DcbCodec(),
        DczCodec(),
    ]
    assert all(isinstance(codec, BufferingBitStreamCodec) for codec in buffering)
    assert not isinstance(RunLengthCodec(), BufferingBitStreamCodec)
    assert not isinstance(MorseCodec(), BufferingBitStreamCodec)


def test_run_length_wire_vector_roundtrip_and_errors() -> None:
    codec = RunLengthCodec()
    input_data = b"aaaaabbbccd"
    encoded = encode(codec, input_data, len(input_data))
    assert encoded == bytes([97, 0, 5, 98, 0, 3, 99, 0, 2, 100, 0, 1])
    assert decode(codec, encoded, len(input_data)) == input_data
    assert roundtrip(codec, b"") == b""
    long_run = b"x" * 70000
    long_encoded = encode(codec, long_run, len(long_run))
    assert long_encoded == bytes([120, 0xFF, 0xFF, 120, 0x11, 0x71])
    assert decode(codec, long_encoded, len(long_run)) == long_run
    assert roundtrip(codec, bytes(range(256))) == bytes(range(256))

    with pytest.raises(InvalidArgumentError, match="Run-length length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError, match="Run-length length hint must be non-negative"):
        encode(codec, b"", -1)
    with pytest.raises(DcpError):
        decode(codec, bytes([1, 0]), 1)
    with pytest.raises(InvalidArgumentError, match="Run length zero is invalid"):
        decode(codec, bytes([1, 0, 0]), 1)
    with pytest.raises(InvalidArgumentError, match="Run length exceeds hinted output size"):
        decode(codec, bytes([1, 0, 2]), 1)


def test_move_to_front_known_vectors_and_validation() -> None:
    codec = MoveToFrontCodec()
    repeated = b"aaaa"
    repeated_encoded = encode(codec, repeated, len(repeated))
    assert repeated_encoded == bytes([97, 0, 0, 0])
    assert decode(codec, repeated_encoded, len(repeated)) == repeated
    assert roundtrip(codec, b"banana") == b"banana"
    all_bytes = bytes(index % 256 for index in range(256 * 3))
    assert roundtrip(codec, all_bytes) == all_bytes
    assert roundtrip(codec, b"") == b""
    with pytest.raises(InvalidArgumentError, match="MTF length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(DcpError):
        decode(codec, b"", 1)


def test_delta_transform_and_bitstream() -> None:
    values = [100, 103, 100, 50, -25, -25, 0]
    deltas = DeltaCodec.encode(values)
    assert deltas == [100, 3, -3, -50, -75, 0, 25]
    assert DeltaCodec.decode(deltas) == values
    assert DeltaCodec.encode([]) == []
    assert DeltaCodec.decode([]) == []

    output = ByteArrayBitOutputStream()
    DeltaCodec.write_to(output, values, 10)
    encoded = output.to_bytes()
    assert DeltaCodec.read_from(ByteArrayBitInputStream(encoded), 10) == values

    with pytest.raises(InvalidArgumentError, match="Values must not be null"):
        DeltaCodec.encode(None)
    with pytest.raises(InvalidArgumentError, match="Deltas must not be null"):
        DeltaCodec.decode(None)
    with pytest.raises(InvalidArgumentError, match="Delta value out of range"):
        DeltaCodec.encode([LONG_MAX, -2])
    with pytest.raises(InvalidArgumentError, match="Delta decoded value out of range"):
        DeltaCodec.decode([LONG_MAX, 1])
    with pytest.raises(InvalidArgumentError, match="Delta width must be in range 1-64"):
        DeltaCodec.write_to(ByteArrayBitOutputStream(), [1], 0)
    with pytest.raises(InvalidArgumentError, match="Delta width must be in range 1-64"):
        DeltaCodec.read_from(ByteArrayBitInputStream(b""), 65)
    with pytest.raises(InvalidArgumentError, match="Delta count out of range"):
        bad = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad, INT_MAX + 1, 32)
        DeltaCodec.read_from(ByteArrayBitInputStream(bad.to_bytes()), 8)


def test_stream_delta_wire_vectors_and_roundtrips() -> None:
    codec = StreamDeltaEncoder()
    assert encode(codec, bytes([1, 2, 3, 4, 5]), 5) == bytes([1, 1, 1, 1, 1])
    assert encode(codec, bytes([9, 9, 9, 9, 9]), 5) == bytes([9, 0, 0, 0, 0])
    for data in [b"", bytes([1, 2, 3, 4, 5]), bytes([9] * 5), bytes(range(256))]:
        assert roundtrip(codec, data) == data
    with pytest.raises(InvalidArgumentError, match="Stream delta length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError):
        decode(codec, b"", -1)


def test_frame_of_reference_ints_longs_and_validation() -> None:
    ints = list(range(256))
    int_output = ByteArrayBitOutputStream()
    FrameOfReference.write_ints(int_output, ints, 128)
    assert FrameOfReference.read_ints(ByteArrayBitInputStream(int_output.to_bytes())) == ints

    longs = [1000, 1001, 1001, 1002, 1005, 1010, 1_000_000, 1_000_005]
    long_output = ByteArrayBitOutputStream()
    FrameOfReference.write_longs(long_output, longs, 4)
    assert FrameOfReference.read_longs(ByteArrayBitInputStream(long_output.to_bytes())) == longs

    negative = [-50, -49, -48, -10, 0, 20]
    negative_output = ByteArrayBitOutputStream()
    FrameOfReference.write_longs(negative_output, negative, 0)
    assert FrameOfReference.read_longs(ByteArrayBitInputStream(negative_output.to_bytes())) == negative

    empty_output = ByteArrayBitOutputStream()
    FrameOfReference.write_ints(empty_output, [], 0)
    assert FrameOfReference.read_ints(ByteArrayBitInputStream(empty_output.to_bytes())) == []

    int_min_max = [-(1 << 31), (1 << 31) - 1]
    extremes_output = ByteArrayBitOutputStream()
    FrameOfReference.write_ints(extremes_output, int_min_max, 0)
    assert FrameOfReference.read_ints(ByteArrayBitInputStream(extremes_output.to_bytes())) == int_min_max

    long_extremes = [LONG_MIN, LONG_MIN + 1, LONG_MIN + (1 << 62)]
    long_extremes_output = ByteArrayBitOutputStream()
    FrameOfReference.write_longs(long_extremes_output, long_extremes, 0)
    assert FrameOfReference.read_longs(ByteArrayBitInputStream(long_extremes_output.to_bytes())) == long_extremes

    with pytest.raises(InvalidArgumentError, match="FOR residual exceeds 63 bits"):
        FrameOfReference.write_longs(ByteArrayBitOutputStream(), [LONG_MIN, LONG_MAX], 0)
    with pytest.raises(InvalidArgumentError, match="Invalid frame-of-reference header"):
        bad_header = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_header, 0xFFFFFFFF, 32)
        BitStreamCodecSupport.write_unsigned(bad_header, 0, 32)
        FrameOfReference.read_ints(ByteArrayBitInputStream(bad_header.to_bytes()))
    with pytest.raises(InvalidArgumentError, match="Invalid FOR bit width"):
        bad_width = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_width, 1, 32)
        BitStreamCodecSupport.write_unsigned(bad_width, 0, 32)
        BitStreamCodecSupport.write_fixed_width(bad_width, 0, 32)
        BitStreamCodecSupport.write_unsigned(bad_width, 33, 8)
        FrameOfReference.read_ints(ByteArrayBitInputStream(bad_width.to_bytes()))
    with pytest.raises(InvalidArgumentError, match="Invalid FOR bit width"):
        bad_long_width = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_long_width, 1, 32)
        BitStreamCodecSupport.write_unsigned(bad_long_width, 0, 32)
        BitStreamCodecSupport.write_fixed_width(bad_long_width, 0, 64)
        BitStreamCodecSupport.write_unsigned(bad_long_width, 64, 8)
        FrameOfReference.read_longs(ByteArrayBitInputStream(bad_long_width.to_bytes()))
    with pytest.raises(InvalidArgumentError):
        FrameOfReference.write_ints(ByteArrayBitOutputStream(), [1 << 31], 0)


def test_byte_stream_split_wire_vector_and_raw_bit_roundtrips() -> None:
    float_output = ByteArrayBitOutputStream()
    ByteStreamSplit.write_floats(float_output, [1.0])
    assert float_output.to_bytes() == bytes([0, 0, 0, 1, 0, 0, 0x80, 0x3F])
    floats = [0.0, -0.0, 1.5, float("nan"), float("inf"), -12.25]
    float_output = ByteArrayBitOutputStream()
    ByteStreamSplit.write_floats(float_output, floats)
    decoded_floats = ByteStreamSplit.read_floats(ByteArrayBitInputStream(float_output.to_bytes()))
    assert [struct.pack(">f", value) for value in decoded_floats] == [struct.pack(">f", value) for value in floats]

    doubles = [0.0, -0.0, 3.141592653589793, float("nan"), float("-inf"), 42.125]
    double_output = ByteArrayBitOutputStream()
    ByteStreamSplit.write_doubles(double_output, doubles)
    decoded_doubles = ByteStreamSplit.read_doubles(ByteArrayBitInputStream(double_output.to_bytes()))
    assert [struct.pack(">d", value) for value in decoded_doubles] == [struct.pack(">d", value) for value in doubles]
    empty_output = ByteArrayBitOutputStream()
    ByteStreamSplit.write_doubles(empty_output, [])
    assert ByteStreamSplit.read_doubles(ByteArrayBitInputStream(empty_output.to_bytes())) == []

    bad_count = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_count, 0xFFFFFFFF, 32)
    with pytest.raises(InvalidArgumentError, match="Invalid byte-stream-split count"):
        ByteStreamSplit.read_floats(ByteArrayBitInputStream(bad_count.to_bytes()))
    with pytest.raises(InvalidArgumentError, match="Invalid byte-stream-split count"):
        ByteStreamSplit.read_doubles(ByteArrayBitInputStream(bad_count.to_bytes()))


def test_alp_codec_bit_exact_roundtrips_and_validation() -> None:
    doubles = [12.34, 56.78, -0.0, 100.0, float("nan"), float("inf"), 0.0001]
    double_output = ByteArrayBitOutputStream()
    AlpCodec.write_doubles(double_output, doubles)
    decoded_doubles = AlpCodec.read_doubles(ByteArrayBitInputStream(double_output.to_bytes()))
    assert [struct.pack(">d", value) for value in decoded_doubles] == [struct.pack(">d", value) for value in doubles]

    floats = [1.25, -3.5, 0.0, 100000.0, float("nan"), float("-inf")]
    float_output = ByteArrayBitOutputStream()
    AlpCodec.write_floats(float_output, floats)
    decoded_floats = AlpCodec.read_floats(ByteArrayBitInputStream(float_output.to_bytes()))
    assert [struct.pack(">f", value) for value in decoded_floats] == [struct.pack(">f", value) for value in floats]

    empty_output = ByteArrayBitOutputStream()
    AlpCodec.write_doubles(empty_output, [])
    assert AlpCodec.read_doubles(ByteArrayBitInputStream(empty_output.to_bytes())) == []

    bad_exponent = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_exponent, 0, 32)
    BitStreamCodecSupport.write_unsigned(bad_exponent, 19, 8)
    with pytest.raises(InvalidArgumentError, match="ALP exponent out of range"):
        AlpCodec.read_doubles(ByteArrayBitInputStream(bad_exponent.to_bytes()))
    with pytest.raises(InvalidArgumentError, match="ALP exponent out of range"):
        AlpCodec.read_floats(ByteArrayBitInputStream(bad_exponent.to_bytes()))
    bad_count = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_count, 0xFFFFFFFF, 32)
    with pytest.raises(InvalidArgumentError, match="Invalid ALP count"):
        AlpCodec.read_doubles(ByteArrayBitInputStream(bad_count.to_bytes()))


def test_lz77_match_finder_matches_and_validation() -> None:
    data = b"abcabcabcabc"
    finder = Lz77MatchFinder(data, 64, 3, 32, 64)
    assert not finder.find_longest_match(0).found()
    assert finder.find_longest_match(0) == Match.NONE
    for position in range(len(data) - 3):
        finder.insert(position)
    found = finder.find_longest_match(3)
    assert found.found()
    assert found.is_found
    assert found == Match(length=9, distance=3)
    assert Match.NONE == Match(0, 0)
    assert Match() == Match.NONE
    assert Lz77MatchFinder.Match is Match
    assert Match.NONE.is_found is False

    small_window = Lz77MatchFinder(data, 2, 3, 32, 64)
    for position in range(len(data) - 3):
        small_window.insert(position)
    assert not small_window.find_longest_match(3).found()

    default_finder = Lz77MatchFinder(data, 64, 3, 32)
    assert default_finder.find_longest_match(len(data) - 1) == Match.NONE
    default_finder.insert(len(data) - 1)
    with pytest.raises(InvalidArgumentError, match="Position out of range"):
        finder.find_longest_match(-1)
    with pytest.raises(InvalidArgumentError, match="Position out of range"):
        finder.find_longest_match(len(data))
    with pytest.raises(InvalidArgumentError, match="Position out of range"):
        finder.insert(-1)
    with pytest.raises(InvalidArgumentError, match="Invalid LZ77 match finder parameters"):
        Lz77MatchFinder(data, 0, 3, 32, 64)
    with pytest.raises(InvalidArgumentError, match="Input must not be null"):
        Lz77MatchFinder(None, 64, 3, 32, 64)


def test_lz_brotli_roundtrip_compression_and_malformed() -> None:
    for codec in (LzCodec(), BrotliCodec()):
        for input_data in dictionary_inputs():
            assert roundtrip(codec, input_data) == input_data
        repeated = b"r" * 10000 if isinstance(codec, LzCodec) else b"b" * 10000
        encoded = encode(codec, repeated, len(repeated))
        assert len(encoded) < len(repeated) // 10
        assert decode(codec, encoded, len(repeated)) == repeated

    lz = LzCodec()
    with pytest.raises(InvalidArgumentError, match="LZ length hint must be non-negative"):
        encode(lz, b"", None)
    with pytest.raises(InvalidArgumentError, match="LZ length hint must be non-negative"):
        decode(lz, b"", -1)
    bad_lz = ByteArrayBitOutputStream()
    bad_lz.write_bit(Bit.TRUE)
    BitStreamCodecSupport.write_unsigned(bad_lz, 0, 12)
    BitStreamCodecSupport.write_unsigned(bad_lz, 0, 8)
    with pytest.raises(InvalidArgumentError, match="Invalid LZ distance"):
        decode(lz, bad_lz.to_bytes(), 4)
    too_long_lz = ByteArrayBitOutputStream()
    too_long_lz.write_bit(Bit.FALSE)
    BitStreamCodecSupport.write_unsigned(too_long_lz, 97, 8)
    too_long_lz.write_bit(Bit.TRUE)
    BitStreamCodecSupport.write_unsigned(too_long_lz, 1, 12)
    BitStreamCodecSupport.write_unsigned(too_long_lz, 0, 8)
    with pytest.raises(InvalidArgumentError, match="LZ match exceeds declared output length"):
        decode(lz, too_long_lz.to_bytes(), 2)

    brotli = BrotliCodec()
    with pytest.raises(InvalidArgumentError, match="Brotli length hint must be non-negative"):
        encode(brotli, b"", None)
    bad_brotli = ByteArrayBitOutputStream()
    bad_brotli.write_bit(Bit.TRUE)
    BitStreamCodecSupport.write_unsigned(bad_brotli, 0, 16)
    BitStreamCodecSupport.write_unsigned(bad_brotli, 0, 8)
    with pytest.raises(InvalidArgumentError, match="Invalid Brotli distance"):
        decode(brotli, bad_brotli.to_bytes(), 4)


def test_lzw_roundtrip_compression_and_validation() -> None:
    codec = LzwCodec()
    for input_data in dictionary_inputs():
        assert roundtrip(codec, input_data) == input_data
    repeated = b"a" * 20000
    encoded = encode(codec, repeated, len(repeated))
    assert len(encoded) < len(repeated) // 15
    assert decode(codec, encoded, len(repeated)) == repeated
    state = 17
    random_data = bytearray(20000)
    for index in range(len(random_data)):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        random_data[index] = (state >> 16) & 0xFF
    assert roundtrip(codec, bytes(random_data)) == bytes(random_data)
    assert encode(codec, b"", 0) == b""
    assert decode(codec, b"", 0) == b""

    with pytest.raises(InvalidArgumentError, match="LZW length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError, match="LZW length hint must be non-negative"):
        decode(codec, b"", -1)
    with pytest.raises(InvalidArgumentError, match="LZW output exceeds hinted length"):
        decode(codec, encode(codec, b"abc", 3), 2)
    with pytest.raises(InvalidArgumentError, match="LZW length mismatch"):
        decode(codec, encode(codec, b"abc", 3), 4)
    bad_code = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_code, 4095, 12)
    with pytest.raises(InvalidArgumentError, match="Invalid LZW code"):
        decode(codec, bad_code.to_bytes(), 1)


def test_bpe_roundtrip_compression_and_validation() -> None:
    codec = BpeCodec()
    for input_data in dictionary_inputs():
        assert roundtrip(codec, input_data) == input_data
    repeated = b"a" * 4096
    encoded = encode(codec, repeated, len(repeated))
    assert decode(codec, encoded, len(repeated)) == repeated
    assert len(encoded) < len(repeated) // 4
    assert encode(codec, b"", 0) == bytes([0, 0, 0, 0])

    with pytest.raises(InvalidArgumentError, match="BPE length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError, match="BPE length hint"):
        encode(codec, b"", INT_MAX + 1)
    with pytest.raises(InvalidArgumentError, match="Encoded token count out of range"):
        bad_count = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_count, 0xFFFFFFFF, 32)
        decode(codec, bad_count.to_bytes(), 1)
    bad_width = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_width, 1, 32)
    BitStreamCodecSupport.write_unsigned(bad_width, 7, 8)
    with pytest.raises(InvalidArgumentError, match="Unsupported token width"):
        decode(codec, bad_width.to_bytes(), 1)
    bad_merge = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_merge, 1, 32)
    BitStreamCodecSupport.write_unsigned(bad_merge, 16, 8)
    BitStreamCodecSupport.write_unsigned(bad_merge, 1, 16)
    BitStreamCodecSupport.write_unsigned(bad_merge, 256, 16)
    BitStreamCodecSupport.write_unsigned(bad_merge, 256, 16)
    with pytest.raises(InvalidArgumentError, match="BPE merge references invalid token"):
        decode(codec, bad_merge.to_bytes(), 1)
    bad_token = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_token, 1, 32)
    BitStreamCodecSupport.write_unsigned(bad_token, 16, 8)
    BitStreamCodecSupport.write_unsigned(bad_token, 0, 16)
    BitStreamCodecSupport.write_unsigned(bad_token, 256, 16)
    with pytest.raises(InvalidArgumentError, match="Token out of range"):
        decode(codec, bad_token.to_bytes(), 1)


def test_snappy_wire_vectors_roundtrip_compression_and_malformed() -> None:
    codec = SnappyCodec()
    assert encode(codec, b"abcd", 4) == b"\x04\x0cabcd"
    assert encode(codec, b"", 0) == b"\x00"
    assert encode(codec, b"abcdefghabcdefgh", 16) == (b"\x10\x1cabcdefgh\x1e\x08\x00")
    for input_data in dictionary_inputs():
        assert roundtrip(codec, input_data) == input_data
    repeated = b"s" * 10000
    encoded = encode(codec, repeated, len(repeated))
    assert len(encoded) < len(repeated) // 10
    assert decode(codec, encoded, len(repeated)) == repeated

    assert decode(codec, bytes([8, 0x0C]) + b"abcd" + bytes([0x01, 4]), None) == b"abcdabcd"
    assert decode(codec, bytes([8, 0x0C]) + b"abcd" + bytes([0x0F, 4, 0, 0, 0]), None) == b"abcdabcd"

    malformed = [
        bytes([0x80]),
        bytes([0x80] * 6),
        bytes([0xFF, 0xFF, 0xFF, 0xFF, 0x0F]),
        bytes([1, 0x04]),
        bytes([1, 0xF0]),
        bytes([1, 0xF4, 0xFF, 0xFF, 0xFF, 0xFF]),
        bytes([1, 0x00]),
        bytes([8, 1]),
        bytes([8, 0x0C]),
    ]
    for encoded_bad in malformed:
        with pytest.raises(DcpError):
            decode(codec, encoded_bad, None)
    with pytest.raises(InvalidArgumentError, match="Snappy length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError, match="Snappy length hint"):
        encode(codec, b"", INT_MAX + 1)


def test_zstandard_frames_roundtrip_compression_and_malformed() -> None:
    codec = ZstandardCodec()
    assert encode(codec, b"", 0) == bytes([0x28, 0xB5, 0x2F, 0xFD, 0xA0, 0, 0, 0, 0, 1, 0, 0])
    assert encode(codec, b"aaaa", 4) == bytes([0x28, 0xB5, 0x2F, 0xFD, 0xA0, 4, 0, 0, 0, 0x23, 0, 0, 97])
    assert encode(codec, b"abcd", 4) == bytes([0x28, 0xB5, 0x2F, 0xFD, 0xA0, 4, 0, 0, 0, 0x21, 0, 0]) + b"abcd"
    for input_data in dictionary_inputs():
        assert roundtrip(codec, input_data) == input_data
    repeated = b"w" * 20000
    encoded = encode(codec, repeated, len(repeated))
    assert len(encoded) < len(repeated) // 100
    assert decode(codec, encoded, len(repeated)) == repeated

    assert decode(codec, bytes([0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x01, 0, 0]), None) == b""

    data300 = bytes((index + 1) & 0xFF for index in range(300))
    fcs2 = bytearray([0x28, 0xB5, 0x2F, 0xFD, 0x60])
    fcs2.extend([(300 - 256) & 0xFF, ((300 - 256) >> 8) & 0xFF])
    header = 1 | (300 << 3)
    fcs2.extend([header & 0xFF, (header >> 8) & 0xFF, (header >> 16) & 0xFF])
    fcs2.extend(data300)
    assert decode(codec, bytes(fcs2), None) == data300

    fcs8 = bytearray([0x28, 0xB5, 0x2F, 0xFD, 0xE0])
    fcs8.extend(bytes(8))
    fcs8.extend([1, 0, 0])
    assert decode(codec, bytes(fcs8), None) == b""

    for malformed in [
        bytes([0, 0]),
        bytes(9),
    ]:
        with pytest.raises(InvalidArgumentError):
            decode(codec, malformed, None)
    with pytest.raises(InvalidArgumentError, match="Zstandard magic number"):
        decode(codec, bytes([0x28, 0xB5, 0x2F, 0x00, 0x00]), None)
    with pytest.raises(InvalidArgumentError, match="Reserved Zstandard frame header bit"):
        decode(codec, bytes([0x28, 0xB5, 0x2F, 0xFD, 0x08]), None)
    with pytest.raises(InvalidArgumentError, match="checksum is not supported"):
        decode(codec, bytes([0x28, 0xB5, 0x2F, 0xFD, 0x04]), None)
    with pytest.raises(InvalidArgumentError, match="length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError, match="content size out of range"):
        encode(codec, b"", 0x1_0000_0000)
    with pytest.raises(InvalidArgumentError, match="length hint mismatch"):
        decode(codec, encode(codec, b"abc", 3), 4)
    bad_block = bytearray([0x28, 0xB5, 0x2F, 0xFD, 0xA0, 1, 0, 0, 0])
    block_header = 1 | (2 << 1) | (1 << 3)
    bad_block.extend([block_header & 0xFF, (block_header >> 8) & 0xFF, (block_header >> 16) & 0xFF])
    with pytest.raises(InvalidArgumentError, match="Compressed Zstandard blocks are not supported"):
        decode(codec, bytes(bad_block), None)
    bad_type = bytearray([0x28, 0xB5, 0x2F, 0xFD, 0xA0, 1, 0, 0, 0])
    block_header = 1 | (3 << 1) | (1 << 3)
    bad_type.extend([block_header & 0xFF, (block_header >> 8) & 0xFF, (block_header >> 16) & 0xFF])
    with pytest.raises(InvalidArgumentError, match="Reserved Zstandard block type"):
        decode(codec, bytes(bad_type), None)
    bad_size = bytearray([0x28, 0xB5, 0x2F, 0xFD, 0xA0, 1, 0, 0, 0])
    block_header = 1 | (0 << 1) | (131073 << 3)
    bad_size.extend([block_header & 0xFF, (block_header >> 8) & 0xFF, (block_header >> 16) & 0xFF])
    with pytest.raises(InvalidArgumentError, match="block size exceeds maximum"):
        decode(codec, bytes(bad_size), None)


def test_fsst_roundtrip_compression_and_malformed() -> None:
    codec = FsstCodec()
    for input_data in [b"", b"a", b"abcabcabc"]:
        assert roundtrip(codec, input_data) == input_data
    text = b"the data compression primitive string is common and shared dictionary header code. " * 20
    encoded = encode(codec, text, len(text))
    assert decode(codec, encoded, len(text)) == text
    assert len(encoded) < len(text)
    with pytest.raises(InvalidArgumentError, match="FSST length hint must be non-negative"):
        encode(codec, b"", None)
    with pytest.raises(InvalidArgumentError, match="FSST length hint must be non-negative"):
        decode(codec, b"", -1)
    bad_length = bytes([1, 0])
    with pytest.raises(InvalidArgumentError, match="Invalid FSST symbol length"):
        decode(codec, bad_length, 1)
    bad_code = bytes([1, 1, 97, 1])
    with pytest.raises(InvalidArgumentError, match="Invalid FSST symbol code"):
        decode(codec, bad_code, 1)
    too_long = bytes([1, 2, 97, 98, 0])
    with pytest.raises(InvalidArgumentError, match="FSST symbol exceeds hinted output"):
        decode(codec, too_long, 1)


def test_morse_varicode_smaz_and_variable_name() -> None:
    morse = MorseCodec()
    assert encode(morse, b"SOS", 3) == bytes([0x54, 0xA8, 0x54])
    for message in [b"SOS", b"HELLO WORLD 73.", b""]:
        assert roundtrip(morse, message) == message
    with pytest.raises(InvalidArgumentError, match="Unsupported Morse character"):
        encode(morse, b"hello", 5)
    with pytest.raises(InvalidArgumentError, match="Morse length hint must be non-negative"):
        decode(morse, b"", -1)
    bad_morse = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_unsigned(bad_morse, 0, 2)
    with pytest.raises(InvalidArgumentError, match="Empty Morse character code"):
        decode(morse, bad_morse.to_bytes(), 1)

    varicode = VaricodeCodec()
    assert encode(varicode, bytes([0, 1]), 2) == bytes([0xA0])
    for input_data in [b"Variable length code", b"", bytes(range(256))]:
        assert roundtrip(varicode, input_data) == input_data
    with pytest.raises(InvalidArgumentError, match="Varicode length hint must be non-negative"):
        encode(varicode, b"", None)
    out_of_range = ByteArrayBitOutputStream()
    EliasGammaInteger(256).write_to(out_of_range)
    with pytest.raises(InvalidArgumentError, match="Varicode symbol out of range"):
        decode(varicode, out_of_range.to_bytes(), 1)

    smaz = SmazCodec()
    text = b"the data compression primitive string is common and shared. the data string."
    encoded = encode(smaz, text, len(text))
    assert decode(smaz, encoded, len(text)) == text
    assert len(encoded) < len(text)
    assert roundtrip(smaz, b"") == b""
    assert roundtrip(smaz, bytes(range(256))) == bytes(range(256))
    with pytest.raises(DcpError):
        decode(smaz, bytes([254]), 1)
    with pytest.raises(InvalidArgumentError, match="Unknown Smaz code"):
        decode(smaz, bytes([253]), 1)
    with pytest.raises(InvalidArgumentError, match="Smaz literal exceeds hinted output"):
        decode(smaz, bytes([254, 2, 97, 98]), 1)

    variable = VariableNameCodec()
    var_text = b"longVariableName + longVariableName * longVariableName = result; result++;"
    var_encoded = encode(variable, var_text, len(var_text))
    assert decode(variable, var_encoded, len(var_text)) == var_text
    assert len(var_encoded) < len(var_text)
    assert roundtrip(variable, b"") == b""
    with pytest.raises(InvalidArgumentError, match="Unknown record type"):
        decode(variable, bytes([9]), 1)
    with pytest.raises(InvalidArgumentError, match="Name reference out of range"):
        decode(variable, bytes([2, 0, 0]), 1)
    with pytest.raises(InvalidArgumentError, match="Variable-name length hint must be non-negative"):
        decode(variable, b"", -1)


def test_shared_dictionary_hint_immutability_and_validation() -> None:
    dictionary = bytearray(b"shared dictionary bytes")
    hint = SharedDictionaryHint(dictionary, 42)
    dictionary[0] ^= 0xFF
    assert hint.dictionary == b"shared dictionary bytes"
    assert hint.digest == Sha256.digest(hint.dictionary)
    assert hint.content_length == 42
    assert hint.total_length == len(hint.dictionary) + 42
    with pytest.raises(FrozenInstanceError):
        setattr(hint, "content_length", 1)
    with pytest.raises(InvalidArgumentError, match="Dictionary must not be null"):
        SharedDictionaryHint(None, 1)
    with pytest.raises(InvalidArgumentError, match="Content length must be non-negative"):
        SharedDictionaryHint(b"x", -1)


def test_dcb_and_dcz_roundtrip_headers_and_rejections() -> None:
    dictionary = b"dictionary shared web assets with rolling matches and stable digests. " * 32
    content = b"HTTP shared dictionary content: " + dictionary + b" with change."
    hint = SharedDictionaryHint(dictionary, len(content))
    dcb = DcbCodec()
    dcz = DczCodec()
    assert isinstance(dcb, BufferingBitStreamCodec)
    assert isinstance(dcz, BufferingBitStreamCodec)

    dcb_encoded = encode_dictionary(dcb, content, hint)
    dcz_encoded = encode_dictionary(dcz, content, hint)
    assert len(dcb_encoded) > 36
    assert len(dcz_encoded) > 40
    assert dcb_encoded[:4] == bytes([0xFF, 0x44, 0x43, 0x42])
    assert dcz_encoded[:8] == bytes([0x5E, 0x2A, 0x4D, 0x18, 0x20, 0, 0, 0])
    assert dcb_encoded[4:36] == Sha256.digest(dictionary)
    assert dcz_encoded[8:40] == Sha256.digest(dictionary)
    assert decode_dictionary(dcb, dcb_encoded, hint) == content
    assert decode_dictionary(dcz, dcz_encoded, hint) == content

    empty_hint = SharedDictionaryHint(dictionary, 0)
    assert decode_dictionary(dcb, encode_dictionary(dcb, b"", empty_hint), empty_hint) == b""
    assert decode_dictionary(dcz, encode_dictionary(dcz, b"", empty_hint), empty_hint) == b""

    payload = b"dictionary payload"
    payload_hint = SharedDictionaryHint(dictionary, len(payload))
    alternate = bytearray(dictionary)
    alternate[0] ^= 0x01
    wrong_hint = SharedDictionaryHint(alternate, len(payload))
    dcb_payload = encode_dictionary(dcb, payload, payload_hint)
    dcz_payload = encode_dictionary(dcz, payload, payload_hint)
    with pytest.raises(InvalidArgumentError, match="digest mismatch"):
        decode_dictionary(dcb, dcb_payload, wrong_hint)
    with pytest.raises(InvalidArgumentError, match="digest mismatch"):
        decode_dictionary(dcz, dcz_payload, wrong_hint)
    bad_magic = bytearray(dcb_payload)
    bad_magic[0] ^= 1
    with pytest.raises(InvalidArgumentError, match="Invalid shared-dictionary stream magic"):
        decode_dictionary(dcb, bytes(bad_magic), payload_hint)
    with pytest.raises(DcpError):
        decode_dictionary(dcb, dcb_payload[:3], payload_hint)
    with pytest.raises(DcpError):
        decode_dictionary(dcz, dcz_payload[:5], payload_hint)
    with pytest.raises(InvalidArgumentError, match="hint must not be null"):
        decode_dictionary(dcb, dcb_payload, None)
    with pytest.raises(InvalidArgumentError, match="hint must not be null"):
        encode_dictionary(dcb, payload, None)
    with pytest.raises(InvalidArgumentError, match="hint must not be null"):
        encode_dictionary(dcz, payload, None)


def test_dictionary_transport_headers_and_match_ratio() -> None:
    dictionary = b"dictionary shared web assets with rolling matches and stable digests. " * 32
    available = DictionaryTransportSupport.available_dictionary_header(dictionary)
    assert available.startswith(":") and available.endswith(":")
    assert available == ":" + base64.b64encode(Sha256.digest(dictionary)).decode("ascii") + ":"
    assert DictionaryTransportSupport.matches_available_dictionary(available, dictionary)
    assert DictionaryTransportSupport.matches_available_dictionary("  " + available + "\t", dictionary)
    unpadded = ":" + available[1:-1].rstrip("=") + ":"
    assert DictionaryTransportSupport.matches_available_dictionary(unpadded, dictionary)
    assert not DictionaryTransportSupport.matches_available_dictionary(available, b"\x01")
    assert not DictionaryTransportSupport.matches_available_dictionary("invalid", dictionary)
    assert not DictionaryTransportSupport.matches_available_dictionary(":not-base64:", dictionary)

    assert DictionaryTransportSupport.use_as_dictionary_header("/assets/*") == 'match="/assets/*"'
    assert DictionaryTransportSupport.use_as_dictionary_matches('match="/assets/*"', "/assets/app.js")
    assert DictionaryTransportSupport.use_as_dictionary_matches('match="/assets/app.js"', "/assets/app.js")
    assert not DictionaryTransportSupport.use_as_dictionary_matches('match="/assets/*"', "/other/app.js")
    assert not DictionaryTransportSupport.use_as_dictionary_matches("invalid", "/assets/app.js")

    content = b"prefix " + dictionary + b" suffix"
    ratio = DictionaryTransportSupport.dictionary_match_ratio(dictionary, content)
    assert ratio > 0.8
    assert DictionaryTransportSupport.dictionary_match_ratio(b"\x01\x02", content) == 0.0
    assert DictionaryTransportSupport.dictionary_match_ratio(dictionary, b"short") == 0.0

    with pytest.raises(InvalidArgumentError, match="Dictionary must not be null"):
        DictionaryTransportSupport.available_dictionary_header(None)
    with pytest.raises(InvalidArgumentError, match="Header and dictionary must not be null"):
        DictionaryTransportSupport.matches_available_dictionary(None, dictionary)
    with pytest.raises(InvalidArgumentError, match="Header and dictionary must not be null"):
        DictionaryTransportSupport.matches_available_dictionary(available, None)
    with pytest.raises(InvalidArgumentError, match="Match pattern must not be null or empty"):
        DictionaryTransportSupport.use_as_dictionary_header("")
    with pytest.raises(InvalidArgumentError, match="Match pattern must not contain quotes"):
        DictionaryTransportSupport.use_as_dictionary_header('a"b')
    with pytest.raises(InvalidArgumentError, match="Header and request path must not be null"):
        DictionaryTransportSupport.use_as_dictionary_matches(None, "/a")
    with pytest.raises(InvalidArgumentError, match="Header and request path must not be null"):
        DictionaryTransportSupport.use_as_dictionary_matches('match="a"', None)
    with pytest.raises(InvalidArgumentError, match="Dictionary and content must not be null"):
        DictionaryTransportSupport.dictionary_match_ratio(None, content)
    with pytest.raises(InvalidArgumentError, match="Dictionary and content must not be null"):
        DictionaryTransportSupport.dictionary_match_ratio(dictionary, None)


def test_roaring_bitmap_basic_operations_and_pythonic_helpers() -> None:
    bitmap = RoaringBitmap()
    assert bitmap.is_empty()
    assert bitmap.cardinality() == 0
    assert len(bitmap) == 0
    assert not bitmap
    bitmap.add(0)
    bitmap.add(65535)
    bitmap.add(65536)
    bitmap.add(-1)
    bitmap.add(65535)
    assert bitmap.cardinality() == 4
    assert len(bitmap) == 4
    assert bool(bitmap)
    assert bitmap.contains(0)
    assert bitmap.contains(65535)
    assert bitmap.contains(65536)
    assert bitmap.contains(-1)
    assert bitmap.contains(0xFFFFFFFF)
    assert not bitmap.contains(1)
    assert 0 in bitmap
    assert "x" not in bitmap
    assert bitmap.to_array() == [0, 65535, 65536, -1]
    assert bitmap.to_list() == [0, 65535, 65536, -1]
    assert list(bitmap) == [0, 65535, 65536, -1]
    assert bitmap.remove(65535)
    assert not bitmap.remove(65535)
    assert bitmap.cardinality() == 3
    bitmap.discard(1)
    bitmap.clear()
    assert bitmap.is_empty()
    with pytest.raises(InvalidArgumentError):
        bitmap.add(1 << 32)
    with pytest.raises(InvalidArgumentError):
        bitmap.contains(-(1 << 31) - 1)
    instantiated = RoaringBitmap([1, 2, 3])

    assert instantiated.cardinality() == 3
    assert list(instantiated) == [1, 2, 3]
    first = RoaringBitmap.from_values(range(100))
    second = RoaringBitmap.from_values(range(50, 150))
    union = first.union(second)
    assert union.cardinality() == 150
    assert union.contains(0) and union.contains(149)
    assert (first | second) == union
    intersection = first.intersection(second)
    assert intersection.cardinality() == 50
    assert intersection.contains(50) and intersection.contains(99)
    assert not intersection.contains(100)
    assert (first & second) == intersection
    xor_bitmap = first.symmetric_difference(second)
    assert xor_bitmap.cardinality() == 100
    assert xor_bitmap.contains(0) and xor_bitmap.contains(149)
    assert not xor_bitmap.contains(75)
    assert (first ^ second) == xor_bitmap
    assert first.difference(second).cardinality() == 50

    union_copy = first.copy()
    union_copy.or_(second)
    assert union_copy == union
    intersection_copy = first.copy()
    intersection_copy.and_(second)
    assert intersection_copy == intersection
    xor_copy = first.copy()
    xor_copy.xor(second)
    assert xor_copy == xor_bitmap
    java_or = first.copy()
    assert getattr(java_or, "or")(second) is None
    assert java_or.cardinality() == 150

    update = first.copy()
    update |= second
    assert update == union
    update = first.copy()
    update &= second
    assert update == intersection
    update = first.copy()
    update ^= second
    assert update == xor_bitmap
    update = first.copy()
    update.update(second)
    assert update == union
    update = first.copy()
    update.intersection_update(second)
    assert update == intersection
    update = first.copy()
    update.symmetric_difference_update(second)
    assert update == xor_bitmap
    first.update()
    assert first.copy().intersection() == first
    assert first.copy().union() == first


def test_roaring_bitmap_wire_format_and_container_transitions() -> None:
    bitmap = RoaringBitmap.from_values([0])
    output = MockBitOutputStream()
    bitmap.write_to(output)
    assert output.bit_string() == (
        "0000000000000000000000000000000100000000000000000000000000000000000000000000000010000000000000000"
    )
    encoded_output = ByteArrayBitOutputStream()
    bitmap.write_to(encoded_output)
    decoded = RoaringBitmap.read_from(ByteArrayBitInputStream(encoded_output.to_bytes()))
    assert decoded == bitmap

    boundary_values = [
        0,
        1,
        65535,
        65536,
        65537,
        0x10000,
        0x12345678,
        -(1 << 31),
        (1 << 31) - 1,
        -1,
    ]
    boundary = RoaringBitmap.from_values(boundary_values)
    wire = ByteArrayBitOutputStream()
    boundary.write_to(wire)
    decoded_boundary = RoaringBitmap.read_from(ByteArrayBitInputStream(wire.to_bytes()))
    assert decoded_boundary == boundary
    assert decoded_boundary.cardinality() == boundary.cardinality()
    assert decoded_boundary.to_array() == boundary.to_array()

    promoted = RoaringBitmap.from_values(range(5000))
    assert promoted.cardinality() == 5000
    assert promoted.contains(4999)
    promoted_wire = ByteArrayBitOutputStream()
    promoted.write_to(promoted_wire)
    decoded_promoted = RoaringBitmap.read_from(ByteArrayBitInputStream(promoted_wire.to_bytes()))
    assert decoded_promoted == promoted
    for value in range(4900):
        assert promoted.remove(value)
    assert promoted.cardinality() == 100
    assert promoted.to_array() == list(range(4900, 5000))
    demoted_wire = ByteArrayBitOutputStream()
    promoted.write_to(demoted_wire)
    assert RoaringBitmap.read_from(ByteArrayBitInputStream(demoted_wire.to_bytes())) == promoted

    large_first = RoaringBitmap.from_values(range(6000))
    large_second = RoaringBitmap.from_values(range(3000, 9000))
    large_and = large_first & large_second
    assert large_and.cardinality() == 3000
    assert large_and.contains(3000) and large_and.contains(5999)
    assert not large_and.contains(2999) and not large_and.contains(6000)

    with pytest.raises(InvalidArgumentError, match="Encoded Roaring bitmap truncated"):
        RoaringBitmap.read_from(ByteArrayBitInputStream(b""))
    with pytest.raises(InvalidArgumentError, match="Container count out of range"):
        bad_count = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_count, 70000, 32)
        RoaringBitmap.read_from(ByteArrayBitInputStream(bad_count.to_bytes()))
    with pytest.raises(InvalidArgumentError, match="Array container cardinality out of range"):
        bad_card = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_card, 1, 32)
        BitStreamCodecSupport.write_unsigned(bad_card, 0, 16)
        bad_card.write_bit(Bit.FALSE)
        BitStreamCodecSupport.write_unsigned(bad_card, 4097, 32)
        RoaringBitmap.read_from(ByteArrayBitInputStream(bad_card.to_bytes()))
    with pytest.raises(InvalidArgumentError, match="Bitmap container cardinality out of range"):
        bad_bitmap_card = ByteArrayBitOutputStream()
        BitStreamCodecSupport.write_unsigned(bad_bitmap_card, 1, 32)
        BitStreamCodecSupport.write_unsigned(bad_bitmap_card, 0, 16)
        bad_bitmap_card.write_bit(Bit.TRUE)
        BitStreamCodecSupport.write_unsigned(bad_bitmap_card, 70000, 32)
        RoaringBitmap.read_from(ByteArrayBitInputStream(bad_bitmap_card.to_bytes()))


def test_long_hint_contract_rejects_oversized_hints() -> None:
    oversized = INT_MAX + 1
    codecs: list[ByteCodec] = [
        BpeCodec(),
        BrotliCodec(),
        FsstCodec(),
        LzCodec(),
        LzwCodec(),
        SmazCodec(),
        SnappyCodec(),
        VariableNameCodec(),
        RunLengthCodec(),
        MoveToFrontCodec(),
        StreamDeltaEncoder(),
        MorseCodec(),
        VaricodeCodec(),
    ]
    for codec in codecs:
        output = ByteArrayBitOutputStream()
        with pytest.raises(InvalidArgumentError, match="length hint"):
            codec.encode_to(output, ByteArrayBitInputStream(b""), oversized)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.checked_int_length(None, "Test")
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.checked_int_length(-1, "Test")
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.checked_int_length(oversized, "Test")
