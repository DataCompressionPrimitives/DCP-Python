"""Tests for coded integer primitives ported from DCP-Java."""

from __future__ import annotations

from typing import Protocol

import pytest

from dcp.entities.bit import Bit, BitStreamSerializable
from dcp.entities.primitives.adaptive_rice_integer import AdaptiveRiceInteger
from dcp.entities.primitives.boldi_vigna_integer import BoldiVignaInteger
from dcp.entities.primitives.comma_integer import CommaInteger
from dcp.entities.primitives.elias_delta_integer import EliasDeltaInteger
from dcp.entities.primitives.elias_gamma_integer import EliasGammaInteger
from dcp.entities.primitives.elias_omega_integer import EliasOmegaInteger
from dcp.entities.primitives.escape_integer import EscapeInteger
from dcp.entities.primitives.even_rodeh_integer import EvenRodehInteger
from dcp.entities.primitives.exponential_golomb_integer import ExponentialGolombInteger
from dcp.entities.primitives.fibonacci_integer import FibonacciInteger
from dcp.entities.primitives.gamma_golomb_integer import GammaGolombInteger
from dcp.entities.primitives.golomb_integer import GolombInteger
from dcp.entities.primitives.levenstein_integer import LevensteinInteger
from dcp.entities.primitives.rice_integer import RiceInteger
from dcp.entities.primitives.start_stop_integer import StartStopInteger
from dcp.entities.primitives.taboo_integer import TabooInteger
from dcp.entities.primitives.unary_integer import UnaryInteger
from dcp.entities.primitives.unsigned_integer import UnsignedInteger
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream
from dcp.io.impl import MockBitInputStream, MockBitOutputStream

_LONG_MAX = (1 << 63) - 1


class _Encoded(Protocol):
    @property
    def size_in_bits(self) -> int: ...

    def write_to(self, output: MockBitOutputStream) -> None: ...


def encode(value: _Encoded) -> str:
    output = MockBitOutputStream()
    value.write_to(output)
    bits = output.bit_string()
    assert len(bits) == value.size_in_bits
    return bits


class _InfiniteOnes(BitInputStream):
    def read_bit(self) -> Bit:
        return Bit.TRUE


def test_unary_integer_known_vectors_roundtrip_and_limits() -> None:
    expected = {0: "0", 1: "10", 2: "110", 4: "11110", 10: "1" * 10 + "0"}
    for value, bits in expected.items():
        encoded = UnaryInteger(value)
        assert isinstance(encoded, BitStreamSerializable)
        assert encoded.value == value
        assert encoded.size_in_bits == value + 1
        assert UnaryInteger.size_in_bits_for_value(value) == value + 1
        assert encode(encoded) == bits
        decoded = UnaryInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == UnaryInteger(value)
        assert decoded != UnaryInteger(value + 1)
        assert decoded != "0"
        assert hash(decoded) == hash(value)
        assert str(decoded) == str(value)
        assert "UnaryInteger" in repr(decoded)

    for value in range(0, 100):
        bits = encode(UnaryInteger(value))
        assert UnaryInteger.read_from(MockBitInputStream(bits)).value == value

    maximum = UnaryInteger.MAXIMUM_REASONABLE_VALUE
    assert UnaryInteger(maximum).size_in_bits == maximum + 1
    with pytest.raises(InvalidArgumentError, match="Unary value exceeds reasonable limit"):
        UnaryInteger(maximum + 1)
    with pytest.raises(InvalidArgumentError, match="Unary value exceeds reasonable limit"):
        UnaryInteger.size_in_bits_for_value(maximum + 1)
    with pytest.raises(InvalidArgumentError) as exc_info:
        UnaryInteger(-1)
    assert str(exc_info.value) == "Unsigned numbers cannot be negative. Value: -1"
    with pytest.raises(InvalidArgumentError, match="Unary value exceeds reasonable limit"):
        UnaryInteger.read_from(_InfiniteOnes())


def test_golomb_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, 3, "00"),
        (1, 3, "010"),
        (2, 3, "011"),
        (3, 3, "100"),
        (4, 3, "1010"),
        (5, 3, "1011"),
        (0, 4, "000"),
        (1, 4, "001"),
        (3, 4, "011"),
        (4, 4, "1000"),
        (12, 4, "111000"),
        (0, 1, "0"),
        (5, 1, "111110"),
    ]
    for value, parameter, bits in vectors:
        encoded = GolombInteger(value, parameter)
        assert encoded.value == value
        assert encoded.parameter == parameter
        assert GolombInteger.size_in_bits_for_value(value, parameter) == len(bits)
        assert encode(encoded) == bits
        decoded = GolombInteger.read_from(MockBitInputStream(bits), parameter)
        assert decoded.value == value
        assert decoded.parameter == parameter
        assert decoded == value
        assert decoded == GolombInteger(value, parameter)
        assert str(decoded) == str(value)
        assert "GolombInteger" in repr(decoded)

    for parameter in (1, 2, 3, 4, 5, 7, 8, 13, 32, 100):
        for value in range(0, 250):
            bits = encode(GolombInteger(value, parameter))
            decoded = GolombInteger.read_from(MockBitInputStream(bits), parameter)
            assert decoded.value == value
            assert decoded.parameter == parameter

    max_bits = encode(GolombInteger(_LONG_MAX, _LONG_MAX))
    assert GolombInteger.read_from(MockBitInputStream(max_bits), _LONG_MAX).value == _LONG_MAX
    large_divisor = (1 << 62) + 1
    cutoff = (1 << 62) - 1
    for value in (0, cutoff - 1, cutoff, large_divisor - 1):
        bits = encode(GolombInteger(value, large_divisor))
        assert GolombInteger.read_from(MockBitInputStream(bits), large_divisor).value == value

    with pytest.raises(InvalidArgumentError) as exc_info:
        GolombInteger(-1, 1)
    assert str(exc_info.value) == "Unsigned numbers cannot be negative. Value: -1"
    with pytest.raises(InvalidArgumentError, match="Golomb parameter m must be >= 1"):
        GolombInteger(0, 0)
    with pytest.raises(InvalidArgumentError, match="Golomb parameter m must be >= 1"):
        GolombInteger.size_in_bits_for_value(0, 0)
    with pytest.raises(InvalidArgumentError, match="Golomb parameter m must be >= 1"):
        GolombInteger.read_from(MockBitInputStream("0"), 0)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        GolombInteger(_LONG_MAX + 1, 1)
    with pytest.raises(InvalidArgumentError, match="Decoded value out of range"):
        # quotient 2 with divisor Long.MAX_VALUE overflows a 64-bit signed result.
        GolombInteger.read_from(MockBitInputStream("110" + "0" * 62), _LONG_MAX)


def test_gamma_golomb_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, 3, "10"),
        (1, 3, "110"),
        (2, 3, "111"),
        (3, 3, "0100"),
        (4, 3, "01010"),
        (5, 3, "01011"),
        (0, 1, "1"),
        (3, 1, "00100"),
    ]
    for value, parameter, bits in vectors:
        encoded = GammaGolombInteger(value, parameter)
        assert encoded.value == value
        assert encoded.parameter == parameter
        assert GammaGolombInteger.size_in_bits_for_value(value, parameter) == len(bits)
        assert encode(encoded) == bits
        decoded = GammaGolombInteger.read_from(MockBitInputStream(bits), parameter)
        assert decoded.value == value
        assert decoded.parameter == parameter
        assert decoded == value
        assert decoded == GammaGolombInteger(value, parameter)

    for parameter in (1, 2, 3, 4, 5, 7, 8, 13, 32, 100):
        for value in range(0, 200):
            bits = encode(GammaGolombInteger(value, parameter))
            assert GammaGolombInteger.read_from(MockBitInputStream(bits), parameter).value == value

    max_bits = encode(GammaGolombInteger(_LONG_MAX, _LONG_MAX))
    assert GammaGolombInteger.read_from(MockBitInputStream(max_bits), _LONG_MAX).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Gamma-Golomb parameter m must be >= 1"):
        GammaGolombInteger(0, 0)
    with pytest.raises(InvalidArgumentError, match="Gamma-Golomb parameter m must be >= 1"):
        GammaGolombInteger.size_in_bits_for_value(0, 0)
    with pytest.raises(InvalidArgumentError, match="Gamma-Golomb parameter m must be >= 1"):
        GammaGolombInteger.read_from(MockBitInputStream("1"), 0)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        GammaGolombInteger(-1, 1)
    with pytest.raises(InvalidArgumentError):
        GammaGolombInteger(_LONG_MAX + 1, 1)


def test_exponential_golomb_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, 0, "1"),
        (1, 0, "010"),
        (2, 0, "011"),
        (0, 1, "10"),
        (1, 1, "11"),
        (2, 1, "0100"),
        (3, 1, "0101"),
        (4, 1, "0110"),
        (6, 1, "001000"),
        (7, 1, "001001"),
    ]
    for value, parameter, bits in vectors:
        encoded = ExponentialGolombInteger(value, parameter)
        assert encoded.value == value
        assert encoded.parameter == parameter
        assert ExponentialGolombInteger.size_in_bits_for_value(value, parameter) == len(bits)
        assert encode(encoded) == bits
        decoded = ExponentialGolombInteger.read_from(MockBitInputStream(bits), parameter)
        assert decoded.value == value
        assert decoded.parameter == parameter
        assert decoded == value
        assert decoded == ExponentialGolombInteger(value, parameter)

    for parameter in range(0, 8):
        for value in range(0, 150):
            bits = encode(ExponentialGolombInteger(value, parameter))
            # Equivalence with Gamma-Golomb(2^k).
            assert bits == encode(GammaGolombInteger(value, 1 << parameter))
            assert ExponentialGolombInteger.read_from(MockBitInputStream(bits), parameter).value == value

    for parameter in (62, 63):
        bits = encode(ExponentialGolombInteger(_LONG_MAX, parameter))
        assert ExponentialGolombInteger.read_from(MockBitInputStream(bits), parameter).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Exponential-Golomb order k must be in range 0-63"):
        ExponentialGolombInteger(0, -1)
    with pytest.raises(InvalidArgumentError, match="Exponential-Golomb order k must be in range 0-63"):
        ExponentialGolombInteger(0, 64)
    with pytest.raises(InvalidArgumentError, match="Exponential-Golomb order k must be in range 0-63"):
        ExponentialGolombInteger.size_in_bits_for_value(0, 64)
    with pytest.raises(InvalidArgumentError, match="Exponential-Golomb order k must be in range 0-63"):
        ExponentialGolombInteger.read_from(MockBitInputStream("1"), 64)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        ExponentialGolombInteger(-1, 0)
    with pytest.raises(InvalidArgumentError, match="Exponential-Golomb decoded value out of range"):
        ExponentialGolombInteger.read_from(MockBitInputStream("010" + "0" * 63), 63)
    with pytest.raises(InvalidArgumentError, match="Exponential-Golomb decoded value out of range"):
        ExponentialGolombInteger.read_from(MockBitInputStream("011" + "0" * 62), 62)


def test_rice_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, 0, "0"),
        (1, 0, "10"),
        (2, 0, "110"),
        (0, 2, "000"),
        (1, 2, "001"),
        (2, 2, "010"),
        (3, 2, "011"),
        (4, 2, "1000"),
        (5, 2, "1001"),
        (8, 2, "11000"),
    ]
    for value, parameter, bits in vectors:
        encoded = RiceInteger(value, parameter)
        assert encoded.value == value
        assert encoded.parameter == parameter
        assert RiceInteger.size_in_bits_for_value(value, parameter) == len(bits)
        assert encode(encoded) == bits
        decoded = RiceInteger.read_from(MockBitInputStream(bits), parameter)
        assert decoded.value == value
        assert decoded.parameter == parameter
        assert decoded == value
        assert decoded == RiceInteger(value, parameter)

    for parameter in (0, 1, 2, 3, 4, 7, 13):
        for value in range(0, 150):
            bits = encode(RiceInteger(value, parameter))
            assert bits == encode(GolombInteger(value, 1 << parameter))
            assert RiceInteger.read_from(MockBitInputStream(bits), parameter).value == value

    bits_62 = encode(RiceInteger(_LONG_MAX, 62))
    assert RiceInteger.read_from(MockBitInputStream(bits_62), 62).value == _LONG_MAX
    bits_63 = encode(RiceInteger(_LONG_MAX, 63))
    assert RiceInteger.read_from(MockBitInputStream(bits_63), 63).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Rice parameter k must be in range 0-63"):
        RiceInteger(0, -1)
    with pytest.raises(InvalidArgumentError, match="Rice parameter k must be in range 0-63"):
        RiceInteger(0, 64)
    with pytest.raises(InvalidArgumentError, match="Rice parameter k must be in range 0-63"):
        RiceInteger.size_in_bits_for_value(0, 64)
    with pytest.raises(InvalidArgumentError, match="Rice parameter k must be in range 0-63"):
        RiceInteger.read_from(MockBitInputStream("0"), 64)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        RiceInteger(-1, 0)
    with pytest.raises(InvalidArgumentError, match="Rice decoded value out of range"):
        RiceInteger.read_from(MockBitInputStream("10" + "0" * 63), 63)
    with pytest.raises(InvalidArgumentError, match="Rice decoded value out of range"):
        RiceInteger.read_from(MockBitInputStream("110" + "0" * 62), 62)


def test_adaptive_rice_integer_sequence_roundtrip_and_validation() -> None:
    values = [0, 1, 2, 7, 8, 0, 0]
    expected_next_k = [0, 0, 0, 1, 1, 0, 0]
    expected_codes = ["1", "010", "011", "0001000", "001010", "10", "1"]
    output = MockBitOutputStream()
    k = 0
    for index, value in enumerate(values):
        encoded = AdaptiveRiceInteger(value, k)
        assert encode(encoded) == expected_codes[index]
        assert encoded.value == value
        assert encoded.parameter == k
        encoded.write_to(output)
        k = encoded.next_parameter
        assert k == expected_next_k[index]
    expected_stream = "".join(expected_codes)
    assert output.bit_string() == expected_stream

    input_stream = MockBitInputStream(expected_stream)
    decode_k = 0
    for index, value in enumerate(values):
        decoded = AdaptiveRiceInteger.read_from(input_stream, decode_k)
        assert decoded.value == value
        assert decoded.parameter == decode_k
        assert decoded.next_parameter == expected_next_k[index]
        decode_k = decoded.next_parameter

    sequence = [0, 1, 2, 3, 7, 8, 15, 16, 100, 1000, 0, 0, 0, 1, 5, 50000, 7, 7, 7, 0]
    stream = MockBitOutputStream()
    total_size = 0
    k = 3
    for value in sequence:
        encoded = AdaptiveRiceInteger(value, k)
        encoded.write_to(stream)
        total_size += encoded.size_in_bits
        k = encoded.next_parameter
    assert len(stream.bit_string()) == total_size
    input_stream = MockBitInputStream(stream.bit_string())
    decode_k = 3
    for value in sequence:
        decoded = AdaptiveRiceInteger.read_from(input_stream, decode_k)
        assert decoded.value == value
        decode_k = decoded.next_parameter

    bits_62 = encode(AdaptiveRiceInteger(_LONG_MAX, 62))
    assert AdaptiveRiceInteger.read_from(MockBitInputStream(bits_62), 62).value == _LONG_MAX
    bits_63 = encode(AdaptiveRiceInteger(_LONG_MAX, 63))
    assert AdaptiveRiceInteger.read_from(MockBitInputStream(bits_63), 63).value == _LONG_MAX

    assert AdaptiveRiceInteger(0, 0).next_parameter == 0
    assert AdaptiveRiceInteger(0, 63).next_parameter == 62
    assert AdaptiveRiceInteger(7, 0).next_parameter == 1
    assert AdaptiveRiceInteger(7 << 60, 60).next_parameter == 60
    assert AdaptiveRiceInteger(5, 3).next_parameter == 2
    assert AdaptiveRiceInteger.size_in_bits_for_value(5, 3) == AdaptiveRiceInteger(5, 3).size_in_bits

    with pytest.raises(InvalidArgumentError, match="Adaptive Rice parameter k must be in range 0-63"):
        AdaptiveRiceInteger(0, -1)
    with pytest.raises(InvalidArgumentError, match="Adaptive Rice parameter k must be in range 0-63"):
        AdaptiveRiceInteger(0, 64)
    with pytest.raises(InvalidArgumentError, match="Adaptive Rice parameter k must be in range 0-63"):
        AdaptiveRiceInteger.size_in_bits_for_value(0, 64)
    with pytest.raises(InvalidArgumentError, match="Adaptive Rice parameter k must be in range 0-63"):
        AdaptiveRiceInteger.read_from(MockBitInputStream("1"), 64)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        AdaptiveRiceInteger(-1, 0)
    with pytest.raises(InvalidArgumentError, match="Adaptive Rice decoded value out of range"):
        AdaptiveRiceInteger.read_from(MockBitInputStream("010" + "0" * 63), 63)
    with pytest.raises(InvalidArgumentError, match="Adaptive Rice decoded value out of range"):
        AdaptiveRiceInteger.read_from(MockBitInputStream("011" + "0" * 62), 62)


def test_elias_gamma_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = {
        0: "1",
        1: "010",
        2: "011",
        3: "00100",
        4: "00101",
        5: "00110",
        6: "00111",
        7: "0001000",
        8: "0001001",
        15: "000010000",
    }
    for value, bits in vectors.items():
        encoded = EliasGammaInteger(value)
        assert encoded.value == value
        assert EliasGammaInteger.size_in_bits_for_value(value) == len(bits)
        assert encode(encoded) == bits
        decoded = EliasGammaInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == EliasGammaInteger(value)

    for value in range(0, 500):
        bits = encode(EliasGammaInteger(value))
        assert EliasGammaInteger.read_from(MockBitInputStream(bits)).value == value

    max_bits = encode(EliasGammaInteger(_LONG_MAX))
    assert len(max_bits) == 127
    assert max_bits == "0" * 63 + "1" + "0" * 63
    assert EliasGammaInteger.read_from(MockBitInputStream(max_bits)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Elias Gamma value out of range"):
        EliasGammaInteger.read_from(MockBitInputStream("0" * 64 + "1"))
    with pytest.raises(InvalidArgumentError, match="Elias Gamma value out of range"):
        EliasGammaInteger.read_from(MockBitInputStream("0" * 63 + "1" + "1" + "0" * 62))
    with pytest.raises(InvalidArgumentError) as exc_info:
        EliasGammaInteger(-1)
    assert str(exc_info.value) == "Unsigned numbers cannot be negative. Value: -1"
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        EliasGammaInteger(_LONG_MAX + 1)
    with pytest.raises(InvalidArgumentError):
        EliasGammaInteger.size_in_bits_for_value(-1)


def test_elias_delta_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = {
        0: "1",
        1: "0100",
        2: "0101",
        3: "01100",
        4: "01101",
        5: "01110",
        6: "01111",
        7: "00100000",
        8: "00100001",
    }
    for value, bits in vectors.items():
        encoded = EliasDeltaInteger(value)
        assert encoded.value == value
        assert EliasDeltaInteger.size_in_bits_for_value(value) == len(bits)
        assert encode(encoded) == bits
        decoded = EliasDeltaInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == EliasDeltaInteger(value)

    for value in range(0, 500):
        bits = encode(EliasDeltaInteger(value))
        assert EliasDeltaInteger.read_from(MockBitInputStream(bits)).value == value

    max_bits = encode(EliasDeltaInteger(_LONG_MAX))
    assert EliasDeltaInteger.read_from(MockBitInputStream(max_bits)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Elias Delta value out of range"):
        gamma_63_output = MockBitOutputStream()
        EliasGammaInteger(63).write_to(gamma_63_output)
        EliasDeltaInteger.read_from(MockBitInputStream(gamma_63_output.bit_string() + "1" + "0" * 62))
    with pytest.raises(InvalidArgumentError, match="Elias Delta value out of range"):
        # gamma(64) then no payload needed because leading zero count > 63.
        gamma_64_output = MockBitOutputStream()
        EliasGammaInteger(64).write_to(gamma_64_output)
        EliasDeltaInteger.read_from(MockBitInputStream(gamma_64_output.bit_string()))
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        EliasDeltaInteger(-1)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        EliasDeltaInteger(_LONG_MAX + 1)
    with pytest.raises(InvalidArgumentError):
        EliasDeltaInteger.size_in_bits_for_value(-1)


def test_elias_omega_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = {
        0: "0",
        1: "100",
        2: "110",
        3: "101000",
        4: "101010",
        5: "101100",
        6: "101110",
        7: "1110000",
        8: "1110010",
    }
    for value, bits in vectors.items():
        encoded = EliasOmegaInteger(value)
        assert encoded.value == value
        assert EliasOmegaInteger.size_in_bits_for_value(value) == len(bits)
        assert encode(encoded) == bits
        decoded = EliasOmegaInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == EliasOmegaInteger(value)

    for value in range(0, 500):
        bits = encode(EliasOmegaInteger(value))
        assert EliasOmegaInteger.read_from(MockBitInputStream(bits)).value == value

    max_bits = encode(EliasOmegaInteger(_LONG_MAX))
    assert len(max_bits) == 76
    assert EliasOmegaInteger.read_from(MockBitInputStream(max_bits)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Elias Omega value out of range"):
        EliasOmegaInteger.read_from(MockBitInputStream("1" * 30))
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        EliasOmegaInteger(-1)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        EliasOmegaInteger(_LONG_MAX + 1)
    with pytest.raises(InvalidArgumentError):
        EliasOmegaInteger.size_in_bits_for_value(-1)


def test_fibonacci_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = {
        0: "11",
        1: "011",
        2: "0011",
        3: "1011",
        4: "00011",
        5: "10011",
        6: "01011",
        7: "000011",
        8: "100011",
    }
    for value, bits in vectors.items():
        encoded = FibonacciInteger(value)
        assert encoded.value == value
        assert FibonacciInteger.size_in_bits_for_value(value) == len(bits)
        assert encode(encoded) == bits
        decoded = FibonacciInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == FibonacciInteger(value)

    for value in range(0, 1000):
        bits = encode(FibonacciInteger(value))
        assert FibonacciInteger.read_from(MockBitInputStream(bits)).value == value

    max_bits = encode(FibonacciInteger(_LONG_MAX))
    assert FibonacciInteger.read_from(MockBitInputStream(max_bits)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Fibonacci value out of range"):
        FibonacciInteger.read_from(MockBitInputStream("0" * 200 + "11"))
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        FibonacciInteger(-1)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        FibonacciInteger(_LONG_MAX + 1)
    with pytest.raises(InvalidArgumentError):
        FibonacciInteger.size_in_bits_for_value(-1)


def test_boldi_vigna_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, 2, "10"),
        (1, 2, "110"),
        (2, 2, "111"),
        (3, 2, "01000"),
        (4, 2, "01001"),
        (5, 2, "01010"),
        (6, 2, "01011"),
        (7, 2, "011000"),
        (8, 2, "011001"),
        (0, 3, "100"),
        (1, 3, "1010"),
        (2, 3, "1011"),
        (3, 3, "1100"),
    ]
    for value, parameter, bits in vectors:
        encoded = BoldiVignaInteger(value, parameter)
        assert encoded.value == value
        assert encoded.parameter == parameter
        assert BoldiVignaInteger.size_in_bits_for_value(value, parameter) == len(bits)
        assert encode(encoded) == bits
        decoded = BoldiVignaInteger.read_from(MockBitInputStream(bits), parameter)
        assert decoded.value == value
        assert decoded.parameter == parameter
        assert decoded == value
        assert decoded == BoldiVignaInteger(value, parameter)

    for value in range(0, 150):
        assert encode(BoldiVignaInteger(value, 1)) == encode(EliasGammaInteger(value))

    for parameter in range(1, 16):
        for value in range(0, 80):
            bits = encode(BoldiVignaInteger(value, parameter))
            decoded = BoldiVignaInteger.read_from(MockBitInputStream(bits), parameter)
            assert decoded.value == value
            assert decoded.parameter == parameter
        max_bits = encode(BoldiVignaInteger(_LONG_MAX, parameter))
        assert BoldiVignaInteger.read_from(MockBitInputStream(max_bits), parameter).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        BoldiVignaInteger(-1, 2)
    with pytest.raises(InvalidArgumentError, match="Boldi-Vigna parameter k must be in range 1-15"):
        BoldiVignaInteger(0, 0)
    with pytest.raises(InvalidArgumentError, match="Boldi-Vigna parameter k must be in range 1-15"):
        BoldiVignaInteger(0, 16)
    with pytest.raises(InvalidArgumentError, match="Boldi-Vigna parameter k must be in range 1-15"):
        BoldiVignaInteger.size_in_bits_for_value(0, 16)
    with pytest.raises(InvalidArgumentError, match="Boldi-Vigna parameter k must be in range 1-15"):
        BoldiVignaInteger.read_from(MockBitInputStream("10"), 0)
    with pytest.raises(InvalidArgumentError):
        BoldiVignaInteger(_LONG_MAX + 1, 2)


def test_comma_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, 2, "11"),
        (1, 2, "0111"),
        (2, 2, "1011"),
        (3, 2, "010011"),
        (4, 2, "010111"),
        (8, 2, "101011"),
        (9, 2, "01000011"),
        (64, 2, "1001000111"),
        (0, 1, "1"),
        (1, 1, "01"),
        (2, 1, "001"),
        (0, 8, "11111111"),
        (1, 8, "0000000111111111"),
    ]
    for value, chunk_size, bits in vectors:
        encoded = CommaInteger(value, chunk_size)
        assert encoded.value == value
        assert encoded.chunk_size_in_bits == chunk_size
        assert CommaInteger.size_in_bits_for_value(value, chunk_size) == len(bits)
        assert encode(encoded) == bits
        decoded = CommaInteger.read_from(MockBitInputStream(bits), chunk_size)
        assert decoded.value == value
        assert decoded.chunk_size_in_bits == chunk_size
        assert decoded == value
        assert decoded == CommaInteger(value, chunk_size)

    for chunk_size in (1, 2, 3, 4, 8, 16, 32, 63):
        for value in range(0, 120):
            bits = encode(CommaInteger(value, chunk_size))
            assert CommaInteger.read_from(MockBitInputStream(bits), chunk_size).value == value

    for chunk_size in (2, 3, 8, 32, 63):
        bits = encode(CommaInteger(_LONG_MAX, chunk_size))
        assert CommaInteger.read_from(MockBitInputStream(bits), chunk_size).value == _LONG_MAX
    assert CommaInteger.size_in_bits_for_value(_LONG_MAX, 1) == _LONG_MAX + 1
    assert CommaInteger().value == 0
    assert CommaInteger().chunk_size_in_bits == 2

    with pytest.raises(InvalidArgumentError, match="Chunk size must be in range 1-63"):
        CommaInteger(0, 0)
    with pytest.raises(InvalidArgumentError, match="Chunk size must be in range 1-63"):
        CommaInteger(0, 64)
    with pytest.raises(InvalidArgumentError, match="Chunk size must be in range 1-63"):
        CommaInteger.size_in_bits_for_value(0, 64)
    with pytest.raises(InvalidArgumentError, match="Chunk size must be in range 1-63"):
        CommaInteger.read_from(MockBitInputStream("1"), 0)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        CommaInteger(-1, 2)
    with pytest.raises(InvalidArgumentError, match="Comma decoded value out of range"):
        CommaInteger.read_from(MockBitInputStream("10" * 45 + "11"), 2)


def test_escape_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, (3, 7), "000"),
        (6, (3, 7), "110"),
        (7, (3, 7), "1110000000"),
        (8, (3, 7), "1110000001"),
        (134, (3, 7), "1111111111"),
        (0, (1,), "0"),
        (1, (1, 1, 1), "10"),
        (3, (1, 1, 1), "111"),
    ]
    for value, block_bits, bits in vectors:
        encoded = EscapeInteger(value, block_bits)
        assert encoded.value == value
        assert encoded.block_bits == block_bits
        assert EscapeInteger.size_in_bits_for_value(value, block_bits) == len(bits)
        assert encode(encoded) == bits
        decoded = EscapeInteger.read_from(MockBitInputStream(bits), block_bits)
        assert decoded.value == value
        assert decoded.block_bits == block_bits
        assert decoded == value
        assert decoded == EscapeInteger(value, block_bits)

    # Varargs and keyword forms behave like the sequence form.
    assert encode(EscapeInteger(7, 3, 7)) == "1110000000"
    assert encode(EscapeInteger(7, 3, 7)) == encode(EscapeInteger(value=7, block_bits=[3, 7]))
    assert EscapeInteger.read_from(MockBitInputStream("1110000000"), 3, 7).value == 7

    for value in range(0, 135):
        bits = encode(EscapeInteger(value, 3, 7))
        assert EscapeInteger.read_from(MockBitInputStream(bits), (3, 7)).value == value
    for value in range(0, 300):
        bits = encode(EscapeInteger(value, 8, 8, 32))
        assert EscapeInteger.read_from(MockBitInputStream(bits), (8, 8, 32)).value == value

    max_bits = encode(EscapeInteger(_LONG_MAX, 63, 63))
    assert EscapeInteger.read_from(MockBitInputStream(max_bits), (63, 63)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Value too large for configured Escape blocks"):
        EscapeInteger(135, 3, 7).write_to(MockBitOutputStream())
    with pytest.raises(InvalidArgumentError, match="Value too large for configured Escape blocks"):
        _ = EscapeInteger(135, 3, 7).size_in_bits
    with pytest.raises(InvalidArgumentError, match="Value too large for configured Escape blocks"):
        EscapeInteger.size_in_bits_for_value(135, 3, 7)
    with pytest.raises(InvalidArgumentError, match="Block width must be in range 1-63"):
        EscapeInteger(0, 0)
    with pytest.raises(InvalidArgumentError, match="Block width must be in range 1-63"):
        EscapeInteger(0, 64)
    with pytest.raises(InvalidArgumentError, match="At least one block width is required"):
        EscapeInteger(0)
    with pytest.raises(InvalidArgumentError, match="At least one block width is required"):
        EscapeInteger.read_from(MockBitInputStream("0"))
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        EscapeInteger(-1, 3)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        EscapeInteger(_LONG_MAX + 1, 3)


def test_even_rodeh_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = {
        0: "000",
        1: "001",
        2: "010",
        3: "011",
        4: "1000",
        5: "1010",
        6: "1100",
        7: "1110",
        8: "10010000",
        9: "10010010",
        16: "101100000",
    }
    for value, bits in vectors.items():
        encoded = EvenRodehInteger(value)
        assert encoded.value == value
        assert EvenRodehInteger.size_in_bits_for_value(value) == len(bits)
        assert encode(encoded) == bits
        decoded = EvenRodehInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == EvenRodehInteger(value)

    for value in range(0, 1000):
        bits = encode(EvenRodehInteger(value))
        assert EvenRodehInteger.read_from(MockBitInputStream(bits)).value == value

    max_bits = encode(EvenRodehInteger(_LONG_MAX))
    assert EvenRodehInteger.read_from(MockBitInputStream(max_bits)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Even-Rodeh value out of range"):
        EvenRodehInteger.read_from(MockBitInputStream("111" + "1" + "111111" + "1"))
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        EvenRodehInteger(-1)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        EvenRodehInteger(_LONG_MAX + 1)
    with pytest.raises(InvalidArgumentError):
        EvenRodehInteger.size_in_bits_for_value(-1)


def test_levenstein_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = {
        0: "0",
        1: "10",
        2: "1100",
        3: "1101",
        4: "1110000",
        5: "1110001",
        6: "1110010",
        7: "1110011",
    }
    for value, bits in vectors.items():
        encoded = LevensteinInteger(value)
        assert encoded.value == value
        assert LevensteinInteger.size_in_bits_for_value(value) == len(bits)
        assert encode(encoded) == bits
        decoded = LevensteinInteger.read_from(MockBitInputStream(bits))
        assert decoded.value == value
        assert decoded == value
        assert decoded == LevensteinInteger(value)

    for value in range(0, 1000):
        bits = encode(LevensteinInteger(value))
        assert LevensteinInteger.read_from(MockBitInputStream(bits)).value == value

    max_bits = encode(LevensteinInteger(_LONG_MAX))
    assert LevensteinInteger.read_from(MockBitInputStream(max_bits)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Levenstein value out of range"):
        LevensteinInteger.read_from(MockBitInputStream("1" * 65 + "0"))
    with pytest.raises(InvalidArgumentError, match="Levenstein value out of range"):
        LevensteinInteger.read_from(MockBitInputStream("1" * 6 + "0" + "0" * 23))
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        LevensteinInteger(-1)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        LevensteinInteger(_LONG_MAX + 1)
    with pytest.raises(InvalidArgumentError):
        LevensteinInteger.size_in_bits_for_value(-1)


def test_start_stop_integer_known_vectors_roundtrip_and_validation() -> None:
    vectors = [
        (0, (2, 3), "100"),
        (3, (2, 3), "111"),
        (4, (2, 3), "000000"),
        (35, (2, 3), "011111"),
        (5, (2, 2, 2), "010001"),
        (20, (2, 2, 2), "00000000"),
        (2, (2,), "10"),
    ]
    for value, steps, bits in vectors:
        encoded = StartStopInteger(value, steps)
        assert encoded.value == value
        assert encoded.step_bits == steps
        assert StartStopInteger.size_in_bits_for_value(value, steps) == len(bits)
        assert encode(encoded) == bits
        decoded = StartStopInteger.read_from(MockBitInputStream(bits), steps)
        assert decoded.value == value
        assert decoded.step_bits == steps
        assert decoded == value
        assert decoded == StartStopInteger(value, steps)

    assert encode(StartStopInteger(5, 2, 2, 2)) == "010001"
    assert encode(StartStopInteger(5, 2, 2, 2)) == encode(StartStopInteger(value=5, step_bits=[2, 2, 2]))
    assert StartStopInteger([2, 3]).value == 0
    assert encode(StartStopInteger([2, 3])) == "100"
    assert StartStopInteger.read_from(MockBitInputStream("100"), 2, 3).value == 0

    for value in range(0, 84):
        bits = encode(StartStopInteger(value, 2, 2, 2))
        decoded = StartStopInteger.read_from(MockBitInputStream(bits), (2, 2, 2))
        assert decoded.value == value
    for value in range(0, 104):
        bits = encode(StartStopInteger(value, 3, 7))
        assert StartStopInteger.read_from(MockBitInputStream(bits), (3, 7)).value == value
    for value in range(0, 8):
        bits = encode(StartStopInteger(value, 2, 0))
        assert StartStopInteger.read_from(MockBitInputStream(bits), (2, 0)).value == value

    wide_bits = encode(StartStopInteger(_LONG_MAX, 63))
    assert len(wide_bits) == 63
    assert StartStopInteger.read_from(MockBitInputStream(wide_bits), (63,)).value == _LONG_MAX
    split_bits = encode(StartStopInteger(_LONG_MAX, 62, 1))
    assert len(split_bits) == 64
    assert StartStopInteger.read_from(MockBitInputStream(split_bits), (62, 1)).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Value does not fit in Start-Stop stages"):
        StartStopInteger(36, 2, 3)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        StartStopInteger(-1, 2, 3)
    with pytest.raises(InvalidArgumentError, match="At least one step width is required"):
        StartStopInteger(0)
    with pytest.raises(InvalidArgumentError, match="Step width cannot be negative"):
        StartStopInteger(0, -1)
    with pytest.raises(InvalidArgumentError, match="Cumulative width cannot exceed 63"):
        StartStopInteger(0, 64)
    with pytest.raises(InvalidArgumentError, match="Cumulative width cannot exceed 63"):
        StartStopInteger(0, 60, 4)
    with pytest.raises(InvalidArgumentError, match="A non-final Start-Stop stage cannot have width 63"):
        StartStopInteger(0, 63, 0)
    with pytest.raises(InvalidArgumentError, match="At least one step width is required"):
        StartStopInteger.read_from(MockBitInputStream("0"))
    with pytest.raises(InvalidArgumentError, match="At least one step width is required"):
        StartStopInteger.size_in_bits_for_value(0)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        StartStopInteger(_LONG_MAX + 1, 63)


def test_taboo_integer_known_vectors_roundtrip_and_validation() -> None:
    assert TabooInteger(5).value == 5
    assert TabooInteger(5).taboo_pattern == UnsignedInteger(2, 2)
    assert TabooInteger(7, 10).taboo_pattern == UnsignedInteger(10, 4)
    assert TabooInteger(5, base=10).taboo_pattern == UnsignedInteger(10, 4)
    assert TabooInteger(5, taboo_pattern=10).taboo_pattern == UnsignedInteger(10, 4)
    assert TabooInteger(5, taboo_pattern=UnsignedInteger(10, 4)).taboo_pattern == UnsignedInteger(10, 4)
    assert isinstance(TabooInteger(5), BitStreamSerializable)

    default_pattern = UnsignedInteger(2, 2)
    base3_pattern = UnsignedInteger(3, 2)
    zero_pattern = UnsignedInteger(0, 2)
    unary_one = UnsignedInteger(1, 1)
    unary_zero = UnsignedInteger(0, 1)

    expected = [
        (0, default_pattern, "10"),
        (1, default_pattern, "0010"),
        (2, default_pattern, "0110"),
        (3, default_pattern, "1110"),
        (4, default_pattern, "000010"),
        (0, base3_pattern, "11"),
        (1, base3_pattern, "0011"),
        (2, base3_pattern, "0111"),
        (3, base3_pattern, "1011"),
        (4, base3_pattern, "000011"),
        (0, zero_pattern, "00"),
        (1, zero_pattern, "0100"),
        (2, zero_pattern, "1000"),
        (3, zero_pattern, "1100"),
        (3, unary_one, "0001"),
        (3, unary_zero, "1110"),
    ]
    for value, pattern, bits in expected:
        encoded = TabooInteger(value, pattern)
        assert encoded.value == value
        assert encoded.taboo_pattern == pattern
        assert encode(encoded) == bits
        decoded = TabooInteger.read_from(MockBitInputStream(bits), pattern)
        assert decoded.value == value
        assert decoded.taboo_pattern == pattern
        assert decoded == value
        assert decoded == TabooInteger(value, pattern)
        assert str(decoded) == str(value)
        assert "TabooInteger" in repr(decoded)

    assert TabooInteger(0).size_in_bits == 2
    assert TabooInteger(1).size_in_bits == 4
    assert TabooInteger(3).size_in_bits == 4
    assert TabooInteger(4).size_in_bits == 6
    assert TabooInteger(12, 5).size_in_bits == 9
    assert TabooInteger.size_in_bits_for_value(12, 5) == 9
    assert TabooInteger.size_in_bits_for_value(12, base=5) == 9

    for value in range(0, 120):
        for pattern_value in (2, 3, 4, 5, 10):
            encoded = TabooInteger(value, pattern_value)
            bits = encode(encoded)
            decoded = TabooInteger.read_from(MockBitInputStream(bits), pattern_value)
            assert decoded.value == value
            assert decoded.taboo_pattern.value == pattern_value
    for value in range(0, 25):
        for pattern in (unary_one, unary_zero):
            encoded = TabooInteger(value, pattern)
            bits = encode(encoded)
            assert TabooInteger.read_from(MockBitInputStream(bits), pattern).value == value

    for pattern in (default_pattern, UnsignedInteger(10, 4)):
        bits = encode(TabooInteger(_LONG_MAX, pattern))
        assert TabooInteger.read_from(MockBitInputStream(bits), pattern).value == _LONG_MAX

    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        TabooInteger(-1, 10)
    with pytest.raises(InvalidArgumentError, match="Value cannot be greater than Maximum"):
        TabooInteger(_LONG_MAX + 1, 10)
    with pytest.raises(InvalidArgumentError, match="Taboo pattern must have at least one bit"):
        TabooInteger(1, UnsignedInteger(0, 0))
    with pytest.raises(InvalidArgumentError, match="Taboo pattern must have at least one bit"):
        TabooInteger(1, 0)
    with pytest.raises(InvalidArgumentError, match="Unsigned numbers cannot be negative"):
        TabooInteger(1, -1)
    with pytest.raises(InvalidArgumentError, match="Specify either taboo_pattern or base"):
        TabooInteger(1, 10, base=10)
    with pytest.raises(InvalidArgumentError, match="Taboo pattern must have at least one bit"):
        TabooInteger.read_from(MockBitInputStream("0"), 0)
    with pytest.raises(InvalidArgumentError, match="Value too large to decode"):
        TabooInteger.read_from(MockBitInputStream("11" * 45 + "10"), default_pattern)
