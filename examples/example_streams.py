"""Shared in-memory bitstream adapters and varint helpers for examples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Protocol, TypeVar

from dcp.entities.bit import BitStreamCodec
from dcp.entities.primitives import Base128Varint
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

H = TypeVar("H")
H_contra = TypeVar("H_contra", contravariant=True)

_MAXIMUM_INT_VARINT_BYTES = 5
_INT_MIN = -(1 << 31)
_INT_MAX = (1 << 31) - 1


class _StreamEncoder(Protocol[H_contra]):
    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: H_contra) -> None: ...


class _StreamDecoder(Protocol[H_contra]):
    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: H_contra) -> None: ...


def encode(codec: BitStreamCodec[Optional[int]], input: bytes) -> bytes:
    """Encode ``input`` with a length-hinted codec, defaulting the hint to its size."""

    if input is None:
        raise InvalidArgumentError("Input must not be null.")
    return encode_with_hint(codec, len(input), input)


def encode_with_hint(codec: _StreamEncoder[H], hint: H, input: bytes) -> bytes:
    """Encode ``input`` with an arbitrary codec hint into an in-memory stream."""

    if codec is None:
        raise InvalidArgumentError("Codec must not be null.")
    if input is None:
        raise InvalidArgumentError("Input must not be null.")
    output = ByteArrayBitOutputStream()
    codec.encode_to(output, ByteArrayBitInputStream(input), hint)
    return output.to_bytes()


def decode(codec: BitStreamCodec[Optional[int]], encoded: bytes, length: int) -> bytes:
    """Decode ``encoded`` with a length-hinted codec."""

    if encoded is None:
        raise InvalidArgumentError("Encoded data must not be null.")
    return decode_with_hint(codec, length, encoded)


def decode_with_hint(codec: _StreamDecoder[H], hint: H, encoded: bytes) -> bytes:
    """Decode ``encoded`` using an arbitrary codec hint into an in-memory stream."""

    if codec is None:
        raise InvalidArgumentError("Codec must not be null.")
    if encoded is None:
        raise InvalidArgumentError("Encoded data must not be null.")
    output = ByteArrayBitOutputStream()
    codec.decode_from(ByteArrayBitInputStream(encoded), output, hint)
    return output.to_bytes()


def _validate_int32(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise InvalidArgumentError(f"Varint value must be an integer: {value!r}")
    if value < _INT_MIN or value > _INT_MAX:
        raise InvalidArgumentError("Varint value is out of int range.")


def to_varints(values: Sequence[int]) -> bytes:
    """Encode signed 32-bit integers as a contiguous Base-128 varint stream."""

    if values is None:
        raise InvalidArgumentError("Values must not be null.")
    output = ByteArrayBitOutputStream()
    for value in values:
        _validate_int32(value)
        Base128Varint.write_signed(output, value)
    return output.to_bytes()


def from_varints(data: bytes, count: int) -> list[int]:
    """Decode exactly ``count`` signed 32-bit varints from ``data``."""

    if data is None:
        raise InvalidArgumentError("Data must not be null.")
    if count < 0:
        raise InvalidArgumentError("Count must be non-negative.")
    input_stream = ByteArrayBitInputStream(data)
    return [_read_int_varint(input_stream) for _ in range(count)]


def write_varint(output: bytearray, value: int) -> None:
    """Append one signed 32-bit varint to ``output``."""

    if output is None:
        raise InvalidArgumentError("Output must not be null.")
    _validate_int32(value)
    encoded_output = ByteArrayBitOutputStream()
    Base128Varint.write_signed(encoded_output, value)
    output.extend(encoded_output.to_bytes())


def read_varint(data: bytes, position: int = 0) -> tuple[int, int]:
    """Read one signed 32-bit varint at ``position`` and return ``(value, next_position)``."""

    if data is None:
        raise InvalidArgumentError("Data must not be null.")
    if position < 0 or position >= len(data):
        raise InvalidArgumentError("Truncated varint stream.")
    input_stream = ByteArrayBitInputStream(data, position, len(data) - position)
    value = _read_int_varint(input_stream)
    return value, position + input_stream.metrics.bytes_read


def _read_int_varint(input_stream: ByteArrayBitInputStream) -> int:
    before_bytes = input_stream.metrics.bytes_read
    try:
        decoded = Base128Varint.read_signed(input_stream)
    except InvalidStateError as exception:
        raise InvalidArgumentError("Truncated varint stream.") from exception
    if input_stream.metrics.bytes_read - before_bytes > _MAXIMUM_INT_VARINT_BYTES:
        raise InvalidArgumentError("Varint too long.")
    if decoded < _INT_MIN or decoded > _INT_MAX:
        raise InvalidArgumentError("Varint value is out of int range.")
    return decoded


__all__ = [
    "decode",
    "decode_with_hint",
    "encode",
    "encode_with_hint",
    "from_varints",
    "read_varint",
    "to_varints",
    "write_varint",
]
