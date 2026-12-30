"""Tests for core bit-stream primitives, codec support and entropy utilities."""

from __future__ import annotations

import math
import struct
from decimal import Decimal as PythonDecimal

import pytest

from dcp.entities.bit import Bit, BitStreamCodecSupport, BitStreamSerializable
from dcp.entities.entropy.entropy_util import EntropyUtil
from dcp.entities.primitives import (
    Base128Varint,
    BigDecimal,
    BigInteger,
    BigUnsignedInteger,
    Boolean,
    Decimal,
    DecimalFormat,
    DecimalIntegral,
    DecimalNumber,
    Integer,
    IntegralDecimal,
    UnsignedInteger,
    VarUnsignedInteger,
)
from dcp.errors import InvalidArgumentError
from dcp.io.impl import (
    ByteArrayBitInputStream,
    ByteArrayBitOutputStream,
    MockBitInputStream,
    MockBitOutputStream,
)

LONG_MAX = (1 << 63) - 1
LONG_MIN = -(1 << 63)
INT_MAX = (1 << 31) - 1


def _write(serializable: BitStreamSerializable) -> str:
    output = MockBitOutputStream()
    serializable.write_to(output)
    return output.bit_string()


def test_entropy_util_digits_bits_and_maximums() -> None:
    assert EntropyUtil.find_size_of_digits_to_hold(0, 2) == 1
    assert EntropyUtil.find_size_of_digits_to_hold(1, 2) == 1
    assert EntropyUtil.find_size_of_digits_to_hold(3, 2) == 2
    assert EntropyUtil.find_size_of_digits_to_hold(4, 2) == 3
    assert EntropyUtil.find_size_of_digits_to_hold(2, 3) == 1
    assert EntropyUtil.find_size_of_digits_to_hold(8, 3) == 2
    assert EntropyUtil.find_size_of_digits_to_hold(9, 3) == 3
    assert EntropyUtil.find_size_of_digits_to_hold(9, 10) == 1
    assert EntropyUtil.find_size_of_digits_to_hold(10, 10) == 2
    assert EntropyUtil.find_size_of_digits_to_hold(100, 10) == 3
    with pytest.raises(InvalidArgumentError):
        EntropyUtil.find_size_of_digits_to_hold(10, 1)
    with pytest.raises(InvalidArgumentError):
        EntropyUtil.find_size_of_digits_to_hold(10, 0)

    assert EntropyUtil.find_size_of_bits_to_hold(0) == 0
    assert EntropyUtil.find_size_of_bits_to_hold(1) == 1
    assert EntropyUtil.find_size_of_bits_to_hold(-1) == 2
    assert EntropyUtil.find_size_of_bits_to_hold(2) == 2
    assert EntropyUtil.find_size_of_bits_to_hold(32767) == 15
    assert EntropyUtil.find_size_of_bits_to_hold(-32768) == 17
    assert EntropyUtil.find_size_of_bits_to_hold(LONG_MAX) == 63
    assert EntropyUtil.find_size_of_bits_to_hold(LONG_MIN) == 65

    assert EntropyUtil.find_size_of_bits_to_hold_big(0) == 0
    assert EntropyUtil.find_size_of_bits_to_hold_big(1) == 1
    assert EntropyUtil.find_size_of_bits_to_hold_big(-1) == 2
    assert EntropyUtil.find_size_of_bits_to_hold_big(2) == 2
    assert EntropyUtil.find_size_of_bits_to_hold_big(255) == 8
    assert EntropyUtil.find_size_of_bits_to_hold_big(-128) == 9
    assert EntropyUtil.find_size_of_bits_to_hold_big(LONG_MAX) == 63
    assert EntropyUtil.find_size_of_bits_to_hold_big((1 << 256) - 1) == 256
    assert EntropyUtil.find_size_of_bits_to_hold_big(-((1 << 256) - 1)) == 257
    assert EntropyUtil.find_size_of_bits_to_hold_big((1 << 1024) - 1) == 1024

    assert EntropyUtil.find_maximum_value_representible(0) == 0
    assert EntropyUtil.find_maximum_value_representible(1) == 1
    assert EntropyUtil.find_maximum_value_representible(2) == 3
    assert EntropyUtil.find_maximum_value_representible(8) == 255
    assert EntropyUtil.find_maximum_value_representible(32) == (1 << 32) - 1
    assert EntropyUtil.find_maximum_value_representible(63) == LONG_MAX
    with pytest.raises(InvalidArgumentError):
        EntropyUtil.find_maximum_value_representible(-1)
    with pytest.raises(InvalidArgumentError):
        EntropyUtil.find_maximum_value_representible(64)

    assert EntropyUtil.find_maximum_value_representible_big(0) == 0
    assert EntropyUtil.find_maximum_value_representible_big(63) == LONG_MAX
    assert EntropyUtil.find_maximum_value_representible_big(64) == (1 << 64) - 1
    assert EntropyUtil.find_maximum_value_representible_big(128) == (1 << 128) - 1
    assert EntropyUtil.find_maximum_value_representible_big(1024) == (1 << 1024) - 1
    with pytest.raises(InvalidArgumentError):
        EntropyUtil.find_maximum_value_representible_big(-1)

    import dcp.entities.entropy as entropy

    assert entropy.EntropyUtil is EntropyUtil


def test_boolean_wire_roundtrip_equality_and_validation() -> None:
    assert Boolean().value is False
    assert Boolean().bool() is False
    assert bool(Boolean(True)) is True
    assert not bool(Boolean(False))
    assert Boolean(Bit.TRUE).value is True
    assert Boolean(Bit.FALSE).value is False
    assert Boolean.from_bit(Bit.TRUE) == Boolean(True)
    assert Boolean(True).value is True
    assert Boolean(False).value is False

    assert _write(Boolean(False)) == "0"
    assert _write(Boolean(True)) == "1"
    assert Boolean.read_from(MockBitInputStream("0")).value is False
    assert Boolean.read_from(MockBitInputStream("1")).value is True

    output = ByteArrayBitOutputStream()
    Boolean(True).write_to(output)
    Boolean(False).write_to(output)
    Boolean(True).write_to(output)
    stream = ByteArrayBitInputStream(output.to_bytes())
    assert Boolean.read_from(stream) == Boolean(True)
    assert Boolean.read_from(stream) == Boolean(False)
    assert Boolean.read_from(stream) == Boolean(True)

    true_value = Boolean(True)
    false_value = Boolean(False)
    assert true_value == Boolean(True)
    assert true_value == Bit.TRUE
    assert true_value.__eq__(True) is True
    assert true_value == "1"
    assert true_value == 1
    assert true_value == 1.0
    assert true_value != false_value
    assert false_value == "0"
    assert false_value == 0
    assert true_value != "2"
    assert true_value != 2
    assert true_value != None  # noqa: E711
    assert true_value != object()
    assert str(true_value) == "true"
    assert str(false_value) == "false"
    assert repr(true_value) == "Boolean(True)"
    assert hash(true_value) == hash(True)

    with pytest.raises(InvalidArgumentError):
        Boolean(2)
    with pytest.raises(InvalidArgumentError):
        Boolean("1")  # type: ignore[arg-type]


def test_unsigned_integer_wire_roundtrip_boundaries_and_validation() -> None:
    default = UnsignedInteger(4)
    assert default.value == 0
    assert default.size_in_bits == 4
    assert UnsignedInteger(11, 4).value == 11
    assert UnsignedInteger(value=11, size_in_bits=4).size_in_bits == 4
    assert UnsignedInteger(LONG_MAX, 63).value == LONG_MAX
    assert UnsignedInteger(0, 0).value == 0

    assert _write(UnsignedInteger(1, 1)) == "1"
    assert _write(UnsignedInteger(13, 4)) == "1101"
    assert _write(UnsignedInteger(11, 4)) == "1011"
    assert _write(UnsignedInteger(0, 19)) == "0" * 19
    assert _write(UnsignedInteger(4, 3)) == "100"
    assert _write(UnsignedInteger(0, 0)) == ""

    assert UnsignedInteger.read_from(MockBitInputStream("1011"), 4).value == 11
    assert UnsignedInteger.read_from(MockBitInputStream("011"), 3).value == 3
    assert UnsignedInteger.read_from(MockBitInputStream("10"), 2).value == 2
    assert UnsignedInteger.read_from(MockBitInputStream("0"), 1).value == 0
    assert UnsignedInteger.read_from(MockBitInputStream("1" * 16), 16).value == 65535
    assert UnsignedInteger.read_from(MockBitInputStream(""), 0).value == 0

    assert list(UnsignedInteger(11, 4)) == [Bit.TRUE, Bit.FALSE, Bit.TRUE, Bit.TRUE]
    assert list(UnsignedInteger(0, 0)) == []
    assert UnsignedInteger.from_bits([Bit.TRUE, Bit.FALSE, Bit.TRUE, Bit.TRUE], 4).value == 11
    assert UnsignedInteger.from_bits([Bit.TRUE], 4).value == 8
    assert UnsignedInteger.from_bits([Bit.TRUE, Bit.TRUE], 1).value == 1

    output = ByteArrayBitOutputStream()
    cases = ((3, 5), (12, 231), (16, 65535), (63, LONG_MAX))
    for size, value in cases:
        UnsignedInteger(value, size).write_to(output)
    stream = ByteArrayBitInputStream(output.to_bytes())
    for size, value in cases:
        assert UnsignedInteger.read_from(stream, size).value == value

    first = UnsignedInteger(11, 4)
    assert first == UnsignedInteger(11, 7)
    assert first == 11
    assert first == 11.0
    assert first != 12
    assert first.__eq__(True) is False
    assert first != "11"
    assert first != None  # noqa: E711
    assert str(first) == "11"
    assert repr(first) == "UnsignedInteger(11, 4)"
    assert hash(first) == hash(11)

    with pytest.raises(InvalidArgumentError):
        UnsignedInteger(19, 4)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger(-5, 4)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger(0, 64)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger(0, -1)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger.from_bits([], 64)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger.from_bits([], -1)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger.read_from(MockBitInputStream(""), 64)
    with pytest.raises(InvalidArgumentError):
        UnsignedInteger.read_from(MockBitInputStream(""), -1)


def test_integer_wire_roundtrip_boundaries_and_validation() -> None:
    default = Integer(4)
    assert default.value == 0
    assert default.size_in_bits == 4
    assert Integer(17, 8).value == 17
    assert Integer(17, 8).size_in_bits == 8

    assert _write(Integer(0, 5)) == "00000"
    assert _write(Integer(-13, 5)) == "11101"
    assert _write(Integer(11, 5)) == "01011"
    assert _write(Integer(-4, 4)) == "1100"
    assert _write(Integer(-4, 5)) == "10100"
    assert _write(Integer(1, 5)) == "00001"
    assert _write(Integer(0, 1)) == "0"

    assert Integer.read_from(MockBitInputStream("01011"), 5).value == 11
    assert Integer.read_from(MockBitInputStream("0011"), 4).value == 3
    assert Integer.read_from(MockBitInputStream("010"), 3).value == 2
    assert Integer.read_from(MockBitInputStream("00"), 2).value == 0
    assert Integer.read_from(MockBitInputStream("0" + "1" * 16), 17).value == 65535
    assert Integer.read_from(MockBitInputStream("11011"), 5).value == -11
    assert Integer.read_from(MockBitInputStream("1011"), 4).value == -3
    assert Integer.read_from(MockBitInputStream("110"), 3).value == -2
    assert Integer.read_from(MockBitInputStream("10"), 2).value == 0
    assert Integer.read_from(MockBitInputStream("1" + "1" * 16), 17).value == -65535

    cases = (
        (2, 0),
        (3, -2),
        (5, -13),
        (8, 127),
        (8, -127),
        (64, LONG_MAX),
        (64, LONG_MIN + 1),
    )
    output = ByteArrayBitOutputStream()
    for size, value in cases:
        Integer(value, size).write_to(output)
    stream = ByteArrayBitInputStream(output.to_bytes())
    for size, value in cases:
        decoded = Integer.read_from(stream, size)
        assert decoded.value == value
        assert decoded.size_in_bits == size

    first = Integer(17, 8)
    assert first == Integer(17, 9)
    assert first == 17
    assert first == 17.0
    assert first != 18
    assert first.__eq__(True) is False
    assert first != "17"
    assert first != None  # noqa: E711
    assert str(first) == "17"
    assert repr(first) == "Integer(17, 8)"
    assert int(first) == 17
    assert hash(first) == hash(17)
    assert Integer(-7, 4).is_negative is True

    with pytest.raises(InvalidArgumentError):
        Integer(19, 4)
    with pytest.raises(InvalidArgumentError):
        Integer(LONG_MIN, 64)
    with pytest.raises(InvalidArgumentError):
        Integer(0, 0)
    with pytest.raises(InvalidArgumentError):
        Integer.read_from(MockBitInputStream(""), 0)
    with pytest.raises(InvalidArgumentError):
        Integer.read_from(MockBitInputStream(""), 65)


def test_decimal_formats_integrals_and_wire_vectors() -> None:
    double_format = DecimalFormat.IEEE_754_DOUBLE_64
    assert double_format.sign_bits == 1
    assert double_format.exponent_bits == 11
    assert double_format.mantissa_bits == 52
    assert double_format.exponent_bias == 1023
    assert DecimalFormat.BFLOAT_16.exponent_bias == 127
    assert str(DecimalFormat.BFLOAT_16) == "BFLOAT_16 SignBits: 1 ExponentBits: 8, MantissaBits: 7"

    default_integral = DecimalIntegral()
    assert default_integral == DecimalIntegral.from_double(0.0)
    one = DecimalIntegral.from_double(1.0)
    assert one.is_negative is False
    assert one.exponent_value == 1023
    assert one.mantissa_value == 0
    neg_zero = DecimalIntegral.from_double(-0.0)
    assert neg_zero.is_negative is True
    assert neg_zero.exponent_value == 0
    assert neg_zero.mantissa_value == 0
    float_one = DecimalIntegral.from_float(1.0)
    assert float_one.format is DecimalFormat.IEEE_754_FLOAT_32
    assert float_one.exponent_value == 127
    assert float_one.mantissa_value == 0
    half_bits = struct.unpack(">I", struct.pack(">f", 0.5))[0]
    assert DecimalIntegral.from_bits(half_bits, DecimalFormat.IEEE_754_FLOAT_32) == DecimalIntegral.from_float(0.5)
    assert DecimalIntegral.from_long_bits(0x8000000000000000, double_format) == DecimalIntegral(
        True, 0, 0, double_format
    )
    assert (
        str(DecimalIntegral(True, 255, 1, DecimalFormat.BFLOAT_16))
        == "Sign: - Exponent: 255 Mantissa: 1 Format: BFLOAT_16 SignBits: 1 ExponentBits: 8, MantissaBits: 7"
    )
    with pytest.raises(InvalidArgumentError):
        DecimalIntegral.from_bits(0, DecimalFormat.IEEE_754_QUADRUPLE_128)

    e_bits = "0100000000000101101111110000101010001011000101000101011101101001"
    neg_e_bits = "1100000000000101101111110000101010001011000101000101011101101001"
    assert _write(Decimal(math.e)) == e_bits
    assert _write(Decimal(-math.e)) == neg_e_bits
    assert Decimal.read_from(MockBitInputStream(e_bits)) == math.e
    assert Decimal.read_from(MockBitInputStream(neg_e_bits)) == -math.e
    assert Decimal.read_from(MockBitInputStream(e_bits)).double_value() == math.e

    doubles = (
        0.0,
        -0.0,
        0.1,
        -0.1,
        math.pi,
        -math.pi,
        math.e,
        math.inf,
        -math.inf,
        1.7976931348623157e308,
        5e-324,
    )
    for value in doubles:
        encoded = Decimal(value)
        output = ByteArrayBitOutputStream()
        encoded.write_to(output)
        decoded = Decimal.read_from(ByteArrayBitInputStream(output.to_bytes()))
        assert decoded == value
        assert decoded.decimal_integral == encoded.decimal_integral
    nan_encoded = Decimal(math.nan)
    output = ByteArrayBitOutputStream()
    nan_encoded.write_to(output)
    nan_decoded = Decimal.read_from(ByteArrayBitInputStream(output.to_bytes()))
    assert math.isnan(nan_decoded.double_value())
    assert nan_decoded == math.nan
    assert Decimal(-0.0) != Decimal(0.0)
    assert Decimal(-0.0) != 0.0
    assert Decimal(0.0) == 0.0

    bfloat_integral = DecimalIntegral(True, 255, 1, DecimalFormat.BFLOAT_16)
    bfloat_bits = "1111111110000001"
    assert _write(Decimal(bfloat_integral)) == bfloat_bits
    decoded_bfloat = Decimal.read_from(MockBitInputStream(bfloat_bits), DecimalFormat.BFLOAT_16)
    assert decoded_bfloat.decimal_integral == bfloat_integral
    assert decoded_bfloat.value is None
    assert str(decoded_bfloat) == str(bfloat_integral)
    with pytest.raises(InvalidArgumentError):
        decoded_bfloat.double_value()

    half_integral = DecimalIntegral(True, 31, 1, DecimalFormat.IEEE_754_HALF_16)
    assert _write(Decimal(half_integral)) == "1111110000000001"
    decoded_half = Decimal.read_from(MockBitInputStream("1111110000000001"), DecimalFormat.IEEE_754_HALF_16)
    assert decoded_half.decimal_integral == half_integral

    float32_decimal = Decimal.from_float(0.1)
    assert float32_decimal.format is DecimalFormat.IEEE_754_FLOAT_32
    output = ByteArrayBitOutputStream()
    float32_decimal.write_to(output)
    assert len(output.to_bytes()) == 4
    decoded_float32 = Decimal.read_from(ByteArrayBitInputStream(output.to_bytes()), DecimalFormat.IEEE_754_FLOAT_32)
    assert decoded_float32.decimal_integral == float32_decimal.decimal_integral
    expected_float32 = struct.unpack(">f", struct.pack(">f", 0.1))[0]
    assert decoded_float32.double_value() == expected_float32
    assert decoded_float32 == expected_float32

    assert Decimal().double_value() == 0.0
    assert Decimal(DecimalIntegral(True, 255, 1, DecimalFormat.BFLOAT_16)) == bfloat_integral
    assert Decimal(1) == 1.0
    assert Decimal(1.0).__eq__(True) is False
    assert Decimal(1.0) != "1"
    assert str(Decimal(-math.e)) == str(-math.e)
    assert "Decimal(" in repr(Decimal(1.0))
    with pytest.raises(InvalidArgumentError):
        Decimal("x")  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Decimal(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Decimal(True)
    with pytest.raises(InvalidArgumentError):
        Decimal.read_from(MockBitInputStream("0" * 200), DecimalFormat.IEEE_754_QUADRUPLE_128)
    with pytest.raises(InvalidArgumentError):
        _write(Decimal(DecimalIntegral(True, 1, 1, DecimalFormat.IEEE_754_QUADRUPLE_128)))

    assert IntegralDecimal().value == 0.0
    assert IntegralDecimal(bfloat_integral).value is None
    assert str(IntegralDecimal(bfloat_integral)) == str(bfloat_integral)
    assert IntegralDecimal(one).value == 1.0
    assert IntegralDecimal(one) == 1.0
    assert IntegralDecimal(one) == IntegralDecimal(one)
    assert IntegralDecimal(one) != 2.0
    assert IntegralDecimal.get_double_value(one) == 1.0
    assert IntegralDecimal.get_float_value(float_one) == 1.0
    with pytest.raises(InvalidArgumentError):
        IntegralDecimal.get_double_value(float_one)
    with pytest.raises(InvalidArgumentError):
        IntegralDecimal.get_float_value(one)
    assert hash(IntegralDecimal(one)) == hash(one)


def test_big_unsigned_integer_wire_roundtrip_and_validation() -> None:
    assert BigUnsignedInteger(8).value == 0
    assert BigUnsignedInteger(8).size_in_bits == 8
    assert BigUnsignedInteger(0).size_in_bits == 0
    assert BigUnsignedInteger(255, 8).value == 255
    assert _write(BigUnsignedInteger(255, 8)) == "11111111"
    assert BigUnsignedInteger.read_from(MockBitInputStream("11111111"), 8).value == 255
    assert BigUnsignedInteger.read_from(MockBitInputStream(""), 0).value == 0
    assert _write(BigUnsignedInteger(0, 4)) == "0000"

    large = 123456789012345678901234567890123456789012345678901234567890
    large_encoded = BigUnsignedInteger(large, 200)
    output = MockBitOutputStream()
    large_encoded.write_to(output)
    assert len(output.bit_string()) == 200
    assert BigUnsignedInteger.read_from(MockBitInputStream(output.bit_string()), 200).value == large
    max64 = (1 << 64) - 1
    assert _write(BigUnsignedInteger(max64, 64)) == "1" * 64
    assert BigUnsignedInteger.read_from(MockBitInputStream("1" * 64), 64).value == max64

    unsigned = BigUnsignedInteger(17, 8)
    assert unsigned == BigUnsignedInteger(17, 5)
    assert unsigned == 17
    assert unsigned == 17.0
    assert unsigned != 18
    assert unsigned.__eq__(True) is False
    assert unsigned != "17"
    assert unsigned != None  # noqa: E711
    assert str(unsigned) == "17"
    assert int(unsigned) == 17
    assert hash(unsigned) == hash(17)
    assert "BigUnsignedInteger" in repr(unsigned)

    with pytest.raises(InvalidArgumentError):
        BigUnsignedInteger(-1, 8)
    with pytest.raises(InvalidArgumentError):
        BigUnsignedInteger(256, 8)
    with pytest.raises(InvalidArgumentError):
        BigUnsignedInteger(0, -1)
    with pytest.raises(InvalidArgumentError):
        BigUnsignedInteger(None, 8)
    with pytest.raises(InvalidArgumentError):
        BigUnsignedInteger(None)
    with pytest.raises(InvalidArgumentError):
        BigUnsignedInteger.read_from(MockBitInputStream(""), -1)


def test_big_integer_wire_roundtrip_and_validation() -> None:
    assert BigInteger(8).value == 0
    assert BigInteger(8).size_in_bits == 8
    assert BigInteger(5, 8).value == 5
    assert _write(BigInteger(5, 8)) == "00000101"
    assert _write(BigInteger(-5, 8)) == "10000101"
    assert BigInteger.read_from(MockBitInputStream("00000101"), 8).value == 5
    assert BigInteger.read_from(MockBitInputStream("10000101"), 8).value == -5
    assert _write(BigInteger(0, 1)) == "0"
    assert BigInteger.read_from(MockBitInputStream("0"), 1).value == 0
    assert _write(BigInteger(-128, 9)) == "110000000"
    assert BigInteger.read_from(MockBitInputStream("110000000"), 9).value == -128

    values = [
        0,
        1,
        -1,
        127,
        -127,
        123456789012345678901234567890123456789012345678901234567890,
        -123456789012345678901234567890123456789012345678901234567890,
    ]
    for value in values:
        size = abs(value).bit_length() + 1
        output = MockBitOutputStream()
        BigInteger(value, size).write_to(output)
        assert len(output.bit_string()) == size
        decoded = BigInteger.read_from(MockBitInputStream(output.bit_string()), size)
        assert decoded.value == value
        assert decoded.size_in_bits == size

    signed = BigInteger(17, 8)
    assert signed == BigInteger(17, 9)
    assert signed == 17
    assert signed == 17.0
    assert signed != 18
    assert signed.__eq__(True) is False
    assert signed != "17"
    assert signed != None  # noqa: E711
    assert str(signed) == "17"
    assert int(signed) == 17
    assert hash(signed) == hash(17)
    assert "BigInteger" in repr(signed)

    with pytest.raises(InvalidArgumentError):
        BigInteger(128, 8)
    with pytest.raises(InvalidArgumentError):
        BigInteger(-128, 8)
    with pytest.raises(InvalidArgumentError):
        BigInteger(0, 0)
    with pytest.raises(InvalidArgumentError):
        BigInteger(None, 8)
    with pytest.raises(InvalidArgumentError):
        BigInteger(None)
    with pytest.raises(InvalidArgumentError):
        BigInteger.read_from(MockBitInputStream(""), 0)


def test_decimal_number_parsing_and_comparison() -> None:
    cases = {
        "0": (0, 0, "0"),
        "1": (1, 0, "1"),
        "-1": (-1, 0, "-1"),
        "+42": (42, 0, "42"),
        "100": (100, 0, "100"),
        "1E+2": (1, -2, "100"),
        "123.456": (123456, 3, "123.456"),
        "-123.456": (-123456, 3, "-123.456"),
        "0.000001": (1, 6, "0.000001"),
        "1.2300": (12300, 4, "1.2300"),
        "-12.50": (-1250, 2, "-12.50"),
        "5.": (5, 0, "5"),
        ".5": (5, 1, "0.5"),
        "1e-3": (1, 3, "0.001"),
        " 2.5 ": (25, 1, "2.5"),
        "999999999999999999999999999999.000000000001": (
            999999999999999999999999999999000000000001,
            12,
            "999999999999999999999999999999.000000000001",
        ),
    }
    for text, (unscaled, scale, plain) in cases.items():
        number = DecimalNumber.parse(text)
        assert number == DecimalNumber(unscaled, scale)
        assert number.unscaled_value == unscaled
        assert number.scale == scale
        assert number.to_plain_string() == plain
        assert str(number) == plain

    assert DecimalNumber.zero() == DecimalNumber(0, 0)
    assert DecimalNumber.from_decimal(PythonDecimal("123.456")) == DecimalNumber(123456, 3)
    assert DecimalNumber.from_decimal(PythonDecimal("-12.50")) == DecimalNumber(-1250, 2)
    assert DecimalNumber.from_decimal(PythonDecimal("1E+2")) == DecimalNumber(1, -2)
    assert DecimalNumber(-1250, 2).to_decimal() == PythonDecimal("-12.50")
    assert DecimalNumber(1, -2).to_decimal() == PythonDecimal("1E+2")

    number = DecimalNumber(123456, 3)
    assert number == PythonDecimal("123.456")
    assert PythonDecimal("123.456") == number
    assert number != PythonDecimal("123.4560")
    assert DecimalNumber(1, 0) == 1
    assert DecimalNumber(10, 1) != 1
    assert number != "123.456"
    assert number.__eq__(True) is False
    assert hash(number) == hash(DecimalNumber(123456, 3))
    assert "DecimalNumber" in repr(number)

    for invalid in ("", "abc", ".", "1.2.3", "1e", "1e+", "1e2.3", "1 2", "-.e2"):
        with pytest.raises(InvalidArgumentError):
            DecimalNumber.parse(invalid)
    with pytest.raises(InvalidArgumentError):
        DecimalNumber(0, 1 << 31)
    with pytest.raises(InvalidArgumentError):
        DecimalNumber(0, -(1 << 31) - 1)
    with pytest.raises(InvalidArgumentError):
        DecimalNumber.from_decimal(PythonDecimal("NaN"))
    with pytest.raises(InvalidArgumentError):
        DecimalNumber.from_decimal(PythonDecimal("Infinity"))


def test_big_decimal_wire_roundtrip_vectors_and_validation() -> None:
    zero = BigDecimal(8, 8)
    assert zero.value == DecimalNumber(0, 0)
    assert zero.value_bits == 8
    assert zero.scale_bits == 8
    assert zero.size_in_bits == 16
    assert BigDecimal.with_sizes(8, 8) == zero
    assert _write(zero) == "0" * 16

    known_bits = "10000000000001001110001000000010"
    known = BigDecimal("-12.50", 24, 8)
    assert _write(known) == known_bits
    decoded = BigDecimal.read_from(MockBitInputStream(known_bits), 24, 8)
    assert decoded.value == DecimalNumber(-1250, 2)
    assert decoded == DecimalNumber(-1250, 2)
    assert decoded == PythonDecimal("-12.50")
    assert decoded != PythonDecimal("-12.5")
    assert str(decoded) == "-12.50"

    values = [
        "0",
        "1",
        "-1",
        "123.456",
        "-123.456",
        "0.000001",
        "100",
        "1E+2",
        "999999999999999999999999999999.000000000001",
    ]
    for text in values:
        number = DecimalNumber.parse(text)
        value_bits = abs(number.unscaled_value).bit_length() + 1
        scale_bits = abs(number.scale).bit_length() + 1
        encoded = BigDecimal(number, value_bits, scale_bits)
        output = MockBitOutputStream()
        encoded.write_to(output)
        assert len(output.bit_string()) == encoded.size_in_bits
        decoded_value = BigDecimal.read_from(MockBitInputStream(output.bit_string()), value_bits, scale_bits)
        assert decoded_value.value == number
        assert decoded_value == number
        assert decoded_value == PythonDecimal(text)

    encoded_from_decimal = BigDecimal(PythonDecimal("-12.50"), 24, 8)
    assert encoded_from_decimal == known
    assert encoded_from_decimal == BigDecimal("-12.50", 24, 8)
    assert encoded_from_decimal != None  # noqa: E711
    assert encoded_from_decimal != "-12.50"
    assert encoded_from_decimal.__eq__(True) is False
    assert hash(encoded_from_decimal) == hash(known)
    assert "BigDecimal" in repr(encoded_from_decimal)

    with pytest.raises(InvalidArgumentError):
        BigDecimal(DecimalNumber.parse("128"), 8, 8)
    with pytest.raises(InvalidArgumentError):
        BigDecimal(DecimalNumber.parse("1.23"), 8, 1)
    with pytest.raises(InvalidArgumentError):
        BigDecimal(0, 8)
    with pytest.raises(InvalidArgumentError):
        BigDecimal(8, 0)
    with pytest.raises(InvalidArgumentError):
        BigDecimal(None, 8, 8)
    with pytest.raises(InvalidArgumentError):
        BigDecimal(None, 8)
    with pytest.raises(InvalidArgumentError):
        BigDecimal(True, 8, 8)
    with pytest.raises(InvalidArgumentError):
        BigDecimal.read_from(MockBitInputStream(""), 0, 8)
    with pytest.raises(InvalidArgumentError):
        BigDecimal.read_from(MockBitInputStream(""), 8, 0)

    big_output = ByteArrayBitOutputStream()
    BigInteger(0, 8).write_to(big_output)
    BigInteger(1 << 32, 34).write_to(big_output)
    big_output.flush_bits()
    with pytest.raises(InvalidArgumentError):
        BigDecimal.read_from(ByteArrayBitInputStream(big_output.to_bytes()), 8, 34)


def test_var_unsigned_integer_wire_roundtrip_and_validation() -> None:
    default = VarUnsignedInteger(UnsignedInteger(231, 12), 8)
    assert default.value == 231
    assert default.size_in_bits == 12
    assert default.chunk_size_in_bits == 8
    assert default.chunk_value_bits == 7
    assert default.unsigned_integer == UnsignedInteger(231, 12)

    assert _write(VarUnsignedInteger(UnsignedInteger(7, 12), 8)) == "1000000000000111"
    assert _write(VarUnsignedInteger(UnsignedInteger(91, 13), 8)) == "1000000001011011"

    assert VarUnsignedInteger.read_from(MockBitInputStream("1000000000000111"), 12, 8).value == 7
    assert VarUnsignedInteger.read_from(MockBitInputStream("00000111"), 12, 8).value == 7
    assert VarUnsignedInteger.read_from(MockBitInputStream("00000111"), 18, 8).value == 7
    assert VarUnsignedInteger.read_from(MockBitInputStream("1000000000000111"), 14, 8).value == 7

    chunk_sizes = (8, 9, 10, 11, 13, 16)
    bit_sizes = (12, 14, 17, 24, 31, 40)
    for chunk_size in chunk_sizes:
        for bits in bit_sizes:
            if chunk_size >= bits:
                continue
            maximum = (1 << bits) - 1
            chunk_value_bits = chunk_size - 1
            remainder = bits % chunk_value_bits
            total_chunks = bits // chunk_value_bits + (0 if remainder == 0 else 1)
            for value in (0, 1, maximum // 3, maximum):
                encoded = VarUnsignedInteger(UnsignedInteger(value, bits), chunk_size)
                output = MockBitOutputStream()
                encoded.write_to(output)
                assert len(output.bit_string()) == total_chunks * chunk_size
                decoded = VarUnsignedInteger.read_from(MockBitInputStream(output.bit_string()), bits, chunk_size)
                assert decoded.value == value

    exact = VarUnsignedInteger(UnsignedInteger(91, 14), 8)
    exact_bits = _write(exact)
    assert len(exact_bits) == 16
    assert VarUnsignedInteger.read_from(MockBitInputStream(exact_bits), 14, 8).value == 91
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger.read_from(MockBitInputStream("1000000010000000"), 14, 8)

    first = VarUnsignedInteger(UnsignedInteger(231, 12), 8)
    assert first == VarUnsignedInteger(UnsignedInteger(231, 12), 8)
    assert first == 231
    assert first == 231.0
    assert first != 230
    assert first.__eq__(True) is False
    assert first != "231"
    assert first != None  # noqa: E711
    assert str(first) == "231"
    assert int(first) == 231
    assert hash(first) == hash(231)
    assert "VarUnsignedInteger" in repr(first)

    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger(UnsignedInteger(231, 12), 1)
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger(UnsignedInteger(231, 12), 2)
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger(UnsignedInteger(231, 12), 7)
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger(UnsignedInteger(231, 12), 12)
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger(UnsignedInteger(231, 12), 13)
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger.read_from(MockBitInputStream(""), 12, 12)
    with pytest.raises(InvalidArgumentError):
        VarUnsignedInteger.read_from(MockBitInputStream(""), 12, 7)


def test_base128_varint_wire_vectors_roundtrip_and_validation() -> None:
    for value in (0, 1, 127, 128, 300, 16384, 0xFFFFFFFF, LONG_MAX):
        output = ByteArrayBitOutputStream()
        Base128Varint.write_unsigned(output, value)
        raw = output.to_bytes()
        assert Base128Varint.read_unsigned(ByteArrayBitInputStream(raw)) == value

    known = ByteArrayBitOutputStream()
    Base128Varint.write_unsigned(known, 300)
    assert known.to_bytes() == b"\xac\x02"
    assert Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\xac\x02")) == 300
    assert Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\x00")) == 0
    assert Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\x7f")) == 127
    assert Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\x80\x01")) == 128
    assert Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\xff" * 9 + b"\x01")) == -1

    for value in (0, -1, 1, -2, 2, LONG_MIN, LONG_MAX, -1234567):
        output = ByteArrayBitOutputStream()
        Base128Varint.write_signed(output, value)
        raw = output.to_bytes()
        assert Base128Varint.read_signed(ByteArrayBitInputStream(raw)) == value

    signed_zero = ByteArrayBitOutputStream()
    Base128Varint.write_signed(signed_zero, 0)
    assert signed_zero.to_bytes() == b"\x00"
    signed_neg_one = ByteArrayBitOutputStream()
    Base128Varint.write_signed(signed_neg_one, -1)
    assert signed_neg_one.to_bytes() == b"\x01"

    unsigned_object = Base128Varint.of_unsigned(300)
    assert unsigned_object.value == 300
    assert unsigned_object.is_signed is False
    output = ByteArrayBitOutputStream()
    unsigned_object.write_to(output)
    decoded = Base128Varint.of_unsigned(0).read_from(ByteArrayBitInputStream(output.to_bytes()))
    assert decoded.value == 300
    assert decoded.is_signed is False

    signed_object = Base128Varint.of_signed(-42)
    assert signed_object.value == -42
    assert signed_object.is_signed is True
    output = ByteArrayBitOutputStream()
    signed_object.write_to(output)
    decoded_signed = Base128Varint.of_signed(0).read_from(ByteArrayBitInputStream(output.to_bytes()))
    assert decoded_signed.value == -42
    assert decoded_signed.is_signed is True
    assert signed_object == Base128Varint.of_signed(-42)
    assert signed_object != Base128Varint.of_unsigned(-42)
    assert signed_object == -42
    assert signed_object.__eq__(True) is False
    assert str(signed_object) == "-42"
    assert repr(signed_object) == "Base128Varint.of_signed(-42)"
    assert hash(signed_object) == hash(Base128Varint.of_signed(-42))

    with pytest.raises(InvalidArgumentError):
        Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\x80" * 9 + b"\x02"))
    with pytest.raises(InvalidArgumentError):
        Base128Varint.read_unsigned(ByteArrayBitInputStream(b"\x80" * 10))
    with pytest.raises(InvalidArgumentError):
        Base128Varint.write_unsigned(None, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Base128Varint.read_unsigned(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Base128Varint.write_signed(None, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Base128Varint.read_signed(None)  # type: ignore[arg-type]


def test_codec_support_unsigned_and_fixed_width_helpers() -> None:
    output = MockBitOutputStream()
    BitStreamCodecSupport.write_unsigned(output, 5, 8)
    BitStreamCodecSupport.write_unsigned(output, LONG_MAX, 64)
    BitStreamCodecSupport.write_unsigned(output, 7, 63)
    BitStreamCodecSupport.write_unsigned(output, 9, 65)
    BitStreamCodecSupport.write_unsigned(output, (1 << 64) + 5, 65)
    input_stream = MockBitInputStream(output.bit_string())
    assert BitStreamCodecSupport.read_unsigned(input_stream, 8) == 5
    assert BitStreamCodecSupport.read_unsigned(input_stream, 64) == LONG_MAX
    assert BitStreamCodecSupport.read_unsigned(input_stream, 63) == 7
    assert BitStreamCodecSupport.read_unsigned(input_stream, 65) == 9
    assert BitStreamCodecSupport.read_unsigned(input_stream, 65) == 5

    zero_out = MockBitOutputStream()
    BitStreamCodecSupport.write_unsigned(zero_out, 0, 0)
    assert zero_out.bit_string() == ""
    assert BitStreamCodecSupport.read_unsigned(MockBitInputStream(""), 0) == 0

    negative_64 = MockBitOutputStream()
    BitStreamCodecSupport.write_unsigned(negative_64, -1, 64)
    assert negative_64.bit_string() == "1" * 64
    assert BitStreamCodecSupport.read_unsigned(MockBitInputStream("1" * 64), 64) == -1

    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_unsigned(MockBitOutputStream(), 256, 8)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_unsigned(MockBitOutputStream(), -1, 8)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_unsigned(MockBitOutputStream(), 0, -1)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_unsigned(MockBitInputStream(""), -1)

    single_out = MockBitOutputStream()
    BitStreamCodecSupport.write_fixed_width(single_out, 11, 4)
    assert single_out.bit_string() == "1011"
    empty_out = MockBitOutputStream()
    BitStreamCodecSupport.write_fixed_width(empty_out, 5, 0)
    assert empty_out.bit_string() == ""

    sequence_out = MockBitOutputStream()
    BitStreamCodecSupport.write_fixed_width(sequence_out, [1, 2, 3], 4)
    assert sequence_out.bit_string() == "000100100011"
    sequence_input = MockBitInputStream("000100100011")
    assert BitStreamCodecSupport.read_fixed_width(sequence_input, 3, 4) == [1, 2, 3]
    assert BitStreamCodecSupport.read_fixed_width(MockBitInputStream("1011"), 4) == 11
    assert BitStreamCodecSupport.read_fixed_width(MockBitInputStream(""), 0) == 0

    offset_out = MockBitOutputStream()
    BitStreamCodecSupport.write_fixed_width(offset_out, [9, 1, 2, 3, 9], 4, 1, 3)
    assert offset_out.bit_string() == "000100100011"
    target = [0, 0, 0, 0]
    result = BitStreamCodecSupport.read_fixed_width(MockBitInputStream("000100100011"), target, 4, 1, 2)
    assert result is None
    assert target == [0, 1, 2, 0]

    wide_out = MockBitOutputStream()
    BitStreamCodecSupport.write_fixed_width(wide_out, [LONG_MAX, -1], 64)
    wide_input = MockBitInputStream(wide_out.bit_string())
    assert BitStreamCodecSupport.read_fixed_width(wide_input, 2, 64) == [LONG_MAX, -1]
    wide_target = [0, 0]
    assert BitStreamCodecSupport.read_fixed_width(MockBitInputStream(wide_out.bit_string()), wide_target, 64) is None
    assert wide_target == [LONG_MAX, -1]

    for bad_width in (-1, 65):
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.write_fixed_width(MockBitOutputStream(), 1, bad_width)
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.write_fixed_width(MockBitOutputStream(), [1], bad_width)
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.read_fixed_width(MockBitInputStream(""), 1, bad_width)
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.read_fixed_width(MockBitInputStream(""), [0], bad_width)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_fixed_width(MockBitOutputStream(), None, 4)  # type: ignore[call-overload]
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_fixed_width(MockBitInputStream(""), None, 4)  # type: ignore[call-overload]
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_fixed_width(MockBitOutputStream(), [1], 4, -1, 1)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_fixed_width(MockBitOutputStream(), [1], 4, 0, 2)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_fixed_width(MockBitInputStream(""), -1, 4)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_fixed_width(MockBitInputStream(""), [0], 4, 1, 1)


def test_codec_support_signed_int_double_doubles_and_bytes_helpers() -> None:
    output = MockBitOutputStream()
    BitStreamCodecSupport.write_signed(output, -7, 8)
    assert output.bit_string() == "10000111"
    assert BitStreamCodecSupport.read_signed(MockBitInputStream("10000111"), 8) == -7
    assert BitStreamCodecSupport.read_signed(MockBitInputStream("00000011"), 8) == 3

    output = MockBitOutputStream()
    int_values = (-12345, 12345, 0, INT_MAX, -INT_MAX)
    for value in int_values:
        BitStreamCodecSupport.write_int(output, value)
    input_stream = MockBitInputStream(output.bit_string())
    for value in int_values:
        assert BitStreamCodecSupport.read_int(input_stream) == value
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_int(MockBitOutputStream(), 1 << 31)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_int(MockBitOutputStream(), -(1 << 31))
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_signed(MockBitOutputStream(), 2, 2)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_signed(MockBitInputStream(""), 0)

    doubles = (
        0.0,
        -0.0,
        3.5,
        -2.25,
        math.pi,
        math.inf,
        -math.inf,
        1.7976931348623157e308,
        5e-324,
    )
    for double_value in doubles:
        output = MockBitOutputStream()
        BitStreamCodecSupport.write_double(output, double_value)
        assert output.bit_string() == "".join(f"{byte:08b}" for byte in struct.pack(">d", double_value))
        decoded_double = BitStreamCodecSupport.read_double(MockBitInputStream(output.bit_string()))
        assert struct.pack(">d", decoded_double) == struct.pack(">d", double_value)
    nan_output = MockBitOutputStream()
    BitStreamCodecSupport.write_double(nan_output, math.nan)
    assert math.isnan(BitStreamCodecSupport.read_double(MockBitInputStream(nan_output.bit_string())))

    combined = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_int(combined, -12345)
    BitStreamCodecSupport.write_double(combined, 3.5)
    BitStreamCodecSupport.write_doubles(combined, [1.0, -2.0, 0.25])
    BitStreamCodecSupport.write_little_endian(combined, 0x0102030405060708, 8)
    raw = combined.to_bytes()
    assert len(raw) == 48
    stream = ByteArrayBitInputStream(raw)
    assert BitStreamCodecSupport.read_int(stream) == -12345
    assert BitStreamCodecSupport.read_double(stream) == 3.5
    assert BitStreamCodecSupport.read_doubles(stream) == [1.0, -2.0, 0.25]
    assert BitStreamCodecSupport.read_little_endian(stream, 8) == 0x0102030405060708

    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_doubles(MockBitOutputStream(), None)  # type: ignore[arg-type]
    negative_count = MockBitOutputStream()
    BitStreamCodecSupport.write_int(negative_count, -1)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_doubles(MockBitInputStream(negative_count.bit_string()))

    bytes_out = ByteArrayBitOutputStream()
    BitStreamCodecSupport.write_bytes(bytes_out, b"\x01\x02\xff")
    assert bytes_out.to_bytes() == b"\x01\x02\xff"
    assert BitStreamCodecSupport.read_bytes(ByteArrayBitInputStream(b"\x01\x02\xff"), 3) == b"\x01\x02\xff"
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_bytes(MockBitInputStream(""), -1)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_bytes(ByteArrayBitOutputStream(), None)  # type: ignore[arg-type]

    little_out = MockBitOutputStream()
    BitStreamCodecSupport.write_little_endian(little_out, 0x0102030405060708, 8)
    little_bits = "".join(f"{byte:08b}" for byte in b"\x08\x07\x06\x05\x04\x03\x02\x01")
    assert little_out.bit_string() == little_bits
    assert (
        BitStreamCodecSupport.read_little_endian(MockBitInputStream(little_out.bit_string()), 8) == 0x0102030405060708
    )
    assert BitStreamCodecSupport.read_little_endian(MockBitInputStream(""), 0) == 0
    neg_bytes = MockBitOutputStream()
    BitStreamCodecSupport.write_little_endian(neg_bytes, -1, 8)
    assert BitStreamCodecSupport.read_little_endian(MockBitInputStream(neg_bytes.bit_string()), 8) == -1
    four_bytes = MockBitOutputStream()
    BitStreamCodecSupport.write_little_endian(four_bytes, 0x04030201, 4)
    assert BitStreamCodecSupport.read_little_endian(MockBitInputStream(four_bytes.bit_string()), 4) == 0x04030201
    for bad_count in (-1, 9):
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.write_little_endian(MockBitOutputStream(), 1, bad_count)
        with pytest.raises(InvalidArgumentError):
            BitStreamCodecSupport.read_little_endian(MockBitInputStream(""), bad_count)
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.write_little_endian(None, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.read_little_endian(None, 1)  # type: ignore[arg-type]

    assert BitStreamCodecSupport.checked_int_length(5, "Test") == 5
    assert BitStreamCodecSupport.checked_int_length(0, "Test") == 0
    assert BitStreamCodecSupport.checked_int_length(INT_MAX, "Test") == INT_MAX
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.checked_int_length(None, "Test")
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.checked_int_length(-1, "Test")
    with pytest.raises(InvalidArgumentError):
        BitStreamCodecSupport.checked_int_length(INT_MAX + 1, "Test")
