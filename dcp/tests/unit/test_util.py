"""Tests for bit, ZigZag and SplitMix64 helpers."""

from __future__ import annotations

import pytest

from dcp.entities.bit import Bit
from dcp.errors import InvalidArgumentError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream, MockBitInputStream, MockBitOutputStream
from dcp.util import (
    GAMMA,
    bounded_int,
    mix,
    read_unsigned_long,
    to_signed_64,
    to_unsigned_64,
    unit_double,
    write_unsigned_long,
    zigzag_decode,
    zigzag_encode,
    zigzag_order,
)


def test_signed_unsigned_roundtrip_helpers() -> None:
    assert to_unsigned_64(-1) == (1 << 64) - 1
    assert to_signed_64((1 << 64) - 1) == -1
    assert to_signed_64(5) == 5
    assert to_signed_64(1 << 63) == -(1 << 63)


def test_bit_util_writes_and_reads_fixed_width_fields() -> None:
    output = ByteArrayBitOutputStream()
    write_unsigned_long(output, 0b1011, 4)
    write_unsigned_long(output, -(1 << 32), 40)
    raw = output.to_bytes()
    input_stream = ByteArrayBitInputStream(raw)
    assert read_unsigned_long(input_stream, 4) == 0b1011
    assert read_unsigned_long(input_stream, 40) == to_unsigned_64(-(1 << 32)) & ((1 << 40) - 1)

    wide_output = MockBitOutputStream()
    write_unsigned_long(wide_output, 7, 66)
    assert len(wide_output.bit_string()) == 66
    assert wide_output.bit_string().startswith("00")
    assert wide_output.bit_string().endswith("111")
    assert wide_output.bit_string().count("1") == 3

    wide_input = ByteArrayBitInputStream(b"\x00" * 8 + b"\xe0")
    assert read_unsigned_long(wide_input, 67) == 7
    high_bit_input = ByteArrayBitInputStream(b"\x80")
    with pytest.raises(InvalidArgumentError):
        read_unsigned_long(high_bit_input, 65)
    with pytest.raises(InvalidArgumentError):
        write_unsigned_long(MockBitOutputStream(), 1, -1)
    with pytest.raises(InvalidArgumentError):
        read_unsigned_long(MockBitInputStream(""), -1)


def test_zigzag_known_values_and_widths() -> None:
    cases = [(0, 0), (-1, 1), (1, 2), (-2, 3), (2, 4), (-3, 5)]
    for signed, encoded in cases:
        assert zigzag_encode(signed) == encoded
        assert zigzag_decode(encoded) == signed
    assert zigzag_encode(-(1 << 31), 32) == (1 << 32) - 1
    assert zigzag_decode((1 << 32) - 1, 32) == -(1 << 31)
    assert zigzag_encode((1 << 63) - 1) == (1 << 64) - 2
    assert zigzag_decode((1 << 64) - 2) == (1 << 63) - 1
    with pytest.raises(InvalidArgumentError):
        zigzag_encode(1, 16)
    with pytest.raises(InvalidArgumentError):
        zigzag_decode(1, 8)


def test_zigzag_order_small_matrices() -> None:
    assert zigzag_order(1) == [0]
    assert zigzag_order(2) == [0, 1, 2, 3]
    order = zigzag_order(3)
    assert sorted(order) == list(range(9))
    assert order[:3] == [0, 1, 3]
    with pytest.raises(InvalidArgumentError):
        zigzag_order(0)


def test_mix64_known_values_and_bounds() -> None:
    expected = to_signed_64(0xE220A8397B1DCDAF)
    assert GAMMA == 0x9E3779B97F4A7C15
    assert mix(0) == expected
    assert unit_double(0) == 0.0
    assert 0.0 <= unit_double(-1) < 1.0
    assert bounded_int(0, 10) == 0
    assert bounded_int(-1, 10) == to_unsigned_64(-1) % 10
    with pytest.raises(InvalidArgumentError):
        bounded_int(1, 0)


def test_bit_helpers_accept_bit_instances() -> None:
    output = MockBitOutputStream()
    output.write_bit(Bit.TRUE)
    assert output.bit_string() == "1"
    input_stream = MockBitInputStream("1")
    assert input_stream.read_bit() is Bit.TRUE
