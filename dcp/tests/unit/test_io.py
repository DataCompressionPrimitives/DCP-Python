"""Tests for bit stream implementations and metrics."""

from __future__ import annotations

import io

import pytest

from dcp.entities.bit import Bit
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io import BitOutputStream, BitStreamMetrics
from dcp.io.impl import (
    ByteArrayBitInputStream,
    ByteArrayBitOutputStream,
    ChannelBitInputStream,
    ChannelBitOutputStream,
    MockBitInputStream,
    MockBitOutputStream,
)


def test_metrics_recording_and_reset() -> None:
    metrics = BitStreamMetrics()
    metrics.record_bit_read()
    metrics.record_bits_read(3)
    metrics.record_byte_read()
    metrics.record_bytes_read(2)
    metrics.record_bit_write()
    metrics.record_bits_written(4)
    metrics.record_byte_write()
    metrics.record_bytes_written(2)
    metrics.record_flush()
    assert metrics.bits_read == 4 + 8 + 16
    assert metrics.bytes_read == 3
    assert metrics.bits_written == 5 + 8 + 16
    assert metrics.bytes_written == 3
    assert metrics.flushes == 1
    assert "bitsRead=" in str(metrics)
    metrics.reset()
    assert metrics == BitStreamMetrics()


def test_byte_array_stream_roundtrip_and_metrics() -> None:
    with ByteArrayBitOutputStream() as output:
        for value in (True, False, True, True, False, False, True, True):
            output.write_bit(value)
        output.write_byte(0xA5)
        output.write_bytes(b"\x01\x02\x03")
        output.flush_bits()
        assert len(output) == 5
        assert bytes(output) == b"\xb3\xa5\x01\x02\x03"
        assert output.getvalue() == b"\xb3\xa5\x01\x02\x03"
        assert output.metrics.bits_written == 40
        assert output.metrics.bytes_written == 4
        assert output.metrics.flushes == 1

    with ByteArrayBitInputStream(b"\xb3\xa5\x01\x02\x03") as input_stream:
        bits = [input_stream.read_bit() for _ in range(8)]
        assert [str(bit) for bit in bits] == list("10110011")
        assert input_stream.read_byte() == 0xA5
        assert input_stream.read_bytes(3) == b"\x01\x02\x03"
        assert input_stream.metrics.bytes_read == 4
        assert input_stream.metrics.bits_read == 40
        assert input_stream.available == 0
        with pytest.raises(InvalidStateError):
            input_stream.read_bit()
        with pytest.raises(InvalidStateError):
            input_stream.read_byte()


def test_byte_array_partial_bits_misaligned_and_range() -> None:
    output = ByteArrayBitOutputStream(capacity=1)
    output.write_bit(Bit.TRUE)
    output.write_byte(0xA5)
    output.write_bytes(b"\x01\x02")
    output.write_bit(Bit.TRUE)
    result = output.to_bytes()
    assert result == b"\xd2\x80\x81\x40"
    assert output.metrics.bytes_written == 0
    assert output.metrics.bits_written == 1 + 8 + 16 + 1

    input_stream = ByteArrayBitInputStream(result)
    assert input_stream.read_bit() is Bit.TRUE
    assert input_stream.read_byte() == 0xA5
    assert input_stream.read_bytes(2) == b"\x01\x02"
    assert input_stream.read_bit() is Bit.TRUE
    input_stream.skip_bits(6)
    with pytest.raises(InvalidStateError):
        input_stream.read_bit()

    ranged = ByteArrayBitInputStream(b"\x00\xb3\xff", offset=1, length=1)
    assert ranged.available == 1
    assert ranged.read_bytes(1) == b"\xb3"
    with pytest.raises(IndexOutOfBoundsError):
        ByteArrayBitInputStream(b"\x00", offset=2)
    with pytest.raises(IndexOutOfBoundsError):
        ByteArrayBitInputStream(b"\x00", length=-1)
    with pytest.raises(InvalidArgumentError):
        ranged.read_bytes(-1)
    with pytest.raises(InvalidStateError):
        ranged.read_bytes(1)


def test_byte_array_empty_and_partial_write_helpers() -> None:
    output = ByteArrayBitOutputStream()
    output.write_bytes(b"")
    assert output.to_bytes() == b""
    assert output.metrics.bytes_written == 0
    output.write_bit(Bit.TRUE)
    output.write_bytes(b"")
    assert output.to_bytes() == b"\x80"

    with pytest.raises(InvalidArgumentError):
        ByteArrayBitInputStream(b"").read_bytes(-1)


def test_mock_streams_and_default_input_helpers() -> None:
    mock_input = MockBitInputStream("1011000011110001")
    assert str(mock_input) == "1011000011110001"
    assert mock_input.read_bit() is Bit.TRUE
    assert mock_input.read_bit() is Bit.FALSE
    assert mock_input.read_bits(2) == [Bit.TRUE, Bit.TRUE]
    assert mock_input.read_byte() == 0x0F
    mock_input.skip_bits(1)
    assert mock_input.read_bit() is Bit.FALSE
    assert mock_input.read_bit() is Bit.FALSE
    fresh = MockBitInputStream("101100001")
    assert fresh.read_bytes(1) == b"\xb0"
    assert fresh.read_bits(1) == [Bit.TRUE]
    assert mock_input.metrics == BitStreamMetrics()


def test_mock_stream_errors_and_output_flush() -> None:
    with pytest.raises(InvalidArgumentError):
        MockBitInputStream(None)  # type: ignore[arg-type]
    empty = MockBitInputStream("")
    with pytest.raises(InvalidStateError):
        empty.read_bit()
    with pytest.raises(InvalidArgumentError):
        MockBitInputStream("2").read_bit()
    with pytest.raises(ValueError):
        MockBitInputStream("").read_bits(-1)
    with pytest.raises(ValueError):
        MockBitInputStream("").skip_bits(-1)
    with pytest.raises(ValueError):
        MockBitInputStream("").read_bytes(-1)

    output = MockBitOutputStream()
    output.write_bits([True, False, True])
    assert str(output) == "101"
    output.flush_bits()
    assert output.bit_string() == "10100000"
    output.flush_bits()
    assert output.bit_string() == "10100000"


def test_default_output_helpers_via_collector() -> None:
    class Collector(BitOutputStream):
        def __init__(self) -> None:
            self.bits: list[Bit] = []

        def write_bit(self, bit: object) -> None:
            self.bits.append(Bit.from_bool(bool(bit)))

        def flush_bits(self) -> None:
            pass

    collector = Collector()
    collector.write_byte(0x0A)
    collector.write_bytes(b"\x01\x02")
    collector.write_bits([Bit.TRUE, Bit.FALSE])
    collector.close()
    assert len(collector.bits) == 8 + 16 + 2
    assert collector.metrics == BitStreamMetrics()


def test_channel_streams_and_misaligned_helpers() -> None:
    sink = io.BytesIO()
    with ChannelBitOutputStream(sink, buffer_size=2) as output:
        for value in (True, False, True, True, False, False, True, True):
            output.write_bit(value)
        output.write_byte(0xA5)
        output.write_bytes(b"\x01\x02\x03")
        output.write_bit(Bit.TRUE)
        output.flush_bits()
        assert output.metrics.bits_written == 41
        assert output.metrics.bytes_written == 4
        assert output.metrics.flushes == 1
    raw = sink.getvalue()
    assert raw == b"\xb3\xa5\x01\x02\x03\x80"

    source = io.BytesIO(raw)
    input_stream = ChannelBitInputStream(source, buffer_size=2)
    assert [str(input_stream.read_bit()) for _ in range(8)] == list("10110011")
    assert input_stream.read_byte() == 0xA5
    assert input_stream.read_bytes(3) == b"\x01\x02\x03"
    assert input_stream.read_bit() is Bit.TRUE
    assert input_stream.metrics.bytes_read == 4
    assert input_stream.metrics.bits_read == 41
    input_stream.skip_bits(7)
    with pytest.raises(InvalidStateError):
        input_stream.read_bit()

    misaligned = ChannelBitInputStream(io.BytesIO(b"\xff\xff"))
    assert misaligned.read_bit() is Bit.TRUE
    assert misaligned.read_byte() == 0xFF
    with pytest.raises(InvalidStateError):
        misaligned.read_byte()
    with pytest.raises(InvalidArgumentError):
        ChannelBitInputStream(io.BytesIO(b"")).read_bytes(-1)

    misaligned_output = ChannelBitOutputStream(io.BytesIO(), buffer_size=1)
    misaligned_output.write_bit(Bit.TRUE)
    misaligned_output.write_byte(0x00)
    misaligned_output.write_bytes(b"\xaa")
    misaligned_output.flush_bits()
    assert misaligned_output.metrics.bytes_written == 0
