"""Tests for bit values, buffers, hints and stream contracts."""

from __future__ import annotations

import pytest

from dcp.entities.bit import (
    Bit,
    BitBuffer,
    BitStreamCodec,
    BitStreamSerializable,
    BufferingBitStreamCodec,
    ProgressiveHint,
)
from dcp.errors import DcpError, IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream


def test_bit_helpers_and_strings() -> None:
    assert Bit.from_bool(True) is Bit.TRUE
    assert Bit.from_bool(False) is Bit.FALSE
    assert Bit.from_str("1") is Bit.TRUE
    assert Bit.from_str("0") is Bit.FALSE
    assert Bit.from_char("1") is Bit.TRUE
    assert Bit.from_int(1) is Bit.TRUE
    assert int(Bit.TRUE) == 1
    assert bool(Bit.TRUE)
    assert not bool(Bit.FALSE)
    assert str(Bit.TRUE) == "1"
    assert str(Bit.FALSE) == "0"
    assert repr(Bit.TRUE) == "Bit.TRUE"
    for bad in ("2", "x"):
        with pytest.raises(InvalidArgumentError):
            Bit.from_str(bad)
    with pytest.raises(InvalidArgumentError):
        Bit.from_int(2)


def test_bit_buffer_indexing_slicing_and_equality() -> None:
    buffer = BitBuffer.from_string("10110")
    assert len(buffer) == 5
    assert [str(bit) for bit in buffer] == ["1", "0", "1", "1", "0"]
    assert buffer[0] is Bit.TRUE
    assert buffer[-1] is Bit.FALSE
    assert str(buffer[1:4]) == "011"
    assert str(buffer.sub_buffer(1, 4)) == "011"
    assert str(buffer.sub_buffer(2)) == "110"
    assert str(buffer) == "10110"
    assert "BitBuffer" in repr(buffer)
    assert buffer == BitBuffer.from_string("10110")
    assert buffer != BitBuffer.from_string("00000")
    assert buffer != object()
    buffer[1] = True
    assert str(buffer) == "11110"
    buffer[-1] = Bit.TRUE
    assert str(buffer) == "11111"


def test_bit_buffer_validation_and_append() -> None:
    with pytest.raises(InvalidArgumentError):
        BitBuffer(0)
    with pytest.raises(InvalidArgumentError):
        BitBuffer.from_string("")
    with pytest.raises(IndexOutOfBoundsError):
        _ = BitBuffer(3)[5]
    with pytest.raises(IndexOutOfBoundsError):
        BitBuffer(3)[-5] = True
    with pytest.raises(IndexOutOfBoundsError):
        BitBuffer(3).sub_buffer(-1)
    with pytest.raises(IndexOutOfBoundsError):
        BitBuffer(3).sub_buffer(0, 4)
    with pytest.raises(IndexOutOfBoundsError):
        BitBuffer(3).sub_buffer(2, 1)

    base = BitBuffer.from_bits([True, False, True, True], 3)
    assert str(base) == "101"
    appended = base.append(BitBuffer.from_string("01"))
    assert str(appended) == "10101"
    padded = base.append([True], 3)
    assert str(padded) == "101100"


def test_progressive_hint_contract() -> None:
    hint = ProgressiveHint(4)
    assert hint.logical_unit_count == 4
    assert hint.max_bits_to_read == -1
    assert hint.max_quality_layer == -1
    assert not hint.has_max_bits_to_read
    assert not hint.has_max_quality_layer
    assert hint.allows_quality_layer(100)
    assert not hint.bit_limit_reached(1000)
    assert hint.remaining_bits(5) == -1
    assert "ProgressiveHint" in str(hint)

    limited = ProgressiveHint.with_limits(4, 10, 2)
    assert limited.has_max_bits_to_read
    assert limited.has_max_quality_layer
    assert limited.allows_quality_layer(2)
    assert not limited.allows_quality_layer(3)
    assert limited.bit_limit_reached(10)
    assert limited.remaining_bits(3) == 7
    assert limited.remaining_bits(20) == 0
    assert limited == ProgressiveHint(4, 10, 2)
    with pytest.raises(InvalidArgumentError):
        ProgressiveHint(-1)
    with pytest.raises(InvalidArgumentError):
        ProgressiveHint(1, -2)
    with pytest.raises(InvalidArgumentError):
        ProgressiveHint(1, 0, -2)
    with pytest.raises(InvalidArgumentError):
        limited.allows_quality_layer(-1)
    with pytest.raises(InvalidArgumentError):
        limited.bit_limit_reached(-1)
    with pytest.raises(InvalidArgumentError):
        limited.remaining_bits(-1)


def test_abstract_contracts_are_abstract() -> None:
    with pytest.raises(TypeError):
        BitStreamCodec()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        BitStreamSerializable()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        BitInputStream()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        BitOutputStream()  # type: ignore[abstract]
    assert issubclass(BufferingBitStreamCodec, object)


def test_error_hierarchy() -> None:
    assert issubclass(InvalidArgumentError, (DcpError, ValueError))
    assert issubclass(IndexOutOfBoundsError, (DcpError, IndexError))
    assert issubclass(InvalidStateError, (DcpError, RuntimeError))
