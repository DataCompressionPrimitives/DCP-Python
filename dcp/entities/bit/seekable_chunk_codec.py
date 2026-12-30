"""Independent-chunk container codec with random access and streaming support."""

from __future__ import annotations

from concurrent.futures import Executor, Future
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from dcp.entities.bit import BitStreamCodec
from dcp.entities.constants import BYTES_IN_A_LONG, BYTES_IN_AN_INT
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream, BytesLike
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

_MAGIC = b"DCK1"
_VERSION = 1
_MAGIC_BYTES = len(_MAGIC)
_VERSION_BYTES = 1
_HEADER_BYTES = _MAGIC_BYTES + _VERSION_BYTES + BYTES_IN_AN_INT + BYTES_IN_AN_INT + BYTES_IN_A_LONG
_OFFSET_BYTES = BYTES_IN_A_LONG
_MAXIMUM_ARRAY_LENGTH = (1 << 31) - 1


@dataclass(frozen=True)
class SeekableChunkHint:
    """Immutable container hint: total logical bytes and chunk size in bytes."""

    total_length: int
    chunk_size: int

    def __post_init__(self) -> None:
        if self.total_length < 0:
            raise InvalidArgumentError(f"Total length must be non-negative: {self.total_length}")
        if self.chunk_size <= 0:
            raise InvalidArgumentError(f"Chunk size must be positive: {self.chunk_size}")

    def __str__(self) -> str:
        return f"SeekableChunkCodec.Hint{{totalLength={self.total_length}, chunkSize={self.chunk_size}}}"


@dataclass(frozen=True)
class _Layout:
    chunk_size: int
    chunk_count: int
    total_length: int
    payload_start: int
    offsets: Tuple[int, ...]


class SeekableChunkCodec(BitStreamCodec[Optional[SeekableChunkHint]]):
    """Wrap a byte codec in an independent-chunk seekable container."""

    Hint = SeekableChunkHint

    def __init__(self, delegate: BitStreamCodec[Optional[int]] | None) -> None:
        if delegate is None:
            raise InvalidArgumentError("Delegate codec must not be null.")
        self._delegate = delegate

    def encode_to(
        self,
        output: BitOutputStream,
        input_stream: BitInputStream,
        hint: Optional[SeekableChunkHint],
    ) -> None:
        if output is None or input_stream is None:
            raise InvalidArgumentError("Output and input streams must not be null.")
        if hint is None:
            raise InvalidArgumentError("Seekable chunk hint must not be null.")
        if hint.total_length > _MAXIMUM_ARRAY_LENGTH:
            raise InvalidArgumentError(f"Seekable chunk encode length exceeds array limit: {hint.total_length}")
        length = int(hint.total_length)
        try:
            data = input_stream.read_bytes(length)
        except InvalidStateError as exc:
            raise InvalidArgumentError("Truncated seekable chunk input.") from exc
        container = self.encode(data, hint.chunk_size)
        output.write_bytes(container)

    def decode_from(
        self,
        input_stream: BitInputStream,
        output: BitOutputStream,
        hint: Optional[SeekableChunkHint],
    ) -> None:
        if input_stream is None or output is None:
            raise InvalidArgumentError("Input and output streams must not be null.")
        try:
            magic = input_stream.read_bytes(_MAGIC_BYTES)
            _validate_magic(magic)
            version = input_stream.read_byte() & 0xFF
            if version != _VERSION:
                raise InvalidArgumentError(f"Unsupported seekable chunk container version: {version}")
            chunk_size = _read_int_from_stream(input_stream)
            chunk_count = _read_int_from_stream(input_stream)
            total_length = _read_long_from_stream(input_stream)
        except InvalidStateError as exc:
            raise InvalidArgumentError("Truncated seekable chunk container header.") from exc
        _validate_header(chunk_size, chunk_count, total_length)
        expected_chunk_count = _chunk_count_for(total_length, chunk_size)
        if chunk_count != expected_chunk_count:
            raise InvalidArgumentError("Seekable chunk count does not match container lengths.")
        if hint is not None and (hint.total_length != total_length or hint.chunk_size != chunk_size):
            raise InvalidArgumentError("Seekable chunk hint does not match container header.")
        try:
            offsets = tuple(_read_long_from_stream(input_stream) for _ in range(chunk_count + 1))
        except InvalidStateError as exc:
            raise InvalidArgumentError("Truncated seekable chunk offset table.") from exc
        _validate_offsets(offsets)
        decoded_total = 0
        for index in range(chunk_count):
            encoded_length_long = offsets[index + 1] - offsets[index]
            if encoded_length_long < 0 or encoded_length_long > _MAXIMUM_ARRAY_LENGTH:
                raise InvalidArgumentError("Seekable chunk encoded length out of range.")
            encoded_length = int(encoded_length_long)
            try:
                encoded = input_stream.read_bytes(encoded_length)
            except InvalidStateError as exc:
                raise InvalidArgumentError("Truncated seekable chunk container.") from exc
            raw_length = _raw_chunk_length(total_length, chunk_size, chunk_count, index)
            decoded = self._decode_chunk_bytes(encoded, 0, encoded_length, raw_length)
            output.write_bytes(decoded)
            decoded_total += len(decoded)
        if decoded_total != total_length:
            raise InvalidArgumentError(
                f"Seekable chunk decoded length mismatch. Expected: {total_length} Actual: {decoded_total}"
            )

    def encode(
        self,
        data: BytesLike | None,
        chunk_size: int,
        executor: Optional[Executor] = None,
    ) -> bytes:
        """Encode all chunks sequentially or with an optional executor."""

        if data is None:
            raise InvalidArgumentError("Data must not be null.")
        if chunk_size <= 0:
            raise InvalidArgumentError(f"Chunk size must be positive: {chunk_size}")
        raw = data if isinstance(data, bytes) else bytes(data)
        if len(raw) > _MAXIMUM_ARRAY_LENGTH:
            raise InvalidArgumentError(f"Seekable chunk encode length exceeds array limit: {len(raw)}")
        chunk_count = _chunk_count_for(len(raw), chunk_size)
        encoded_chunks: List[bytes] = []
        if executor is None:
            for index in range(chunk_count):
                encoded_chunks.append(self._encode_single_chunk(raw, index, chunk_size))
        else:
            futures: List[Future[bytes]] = [
                executor.submit(self._encode_single_chunk, raw, index, chunk_size) for index in range(chunk_count)
            ]
            try:
                for future in futures:
                    encoded_chunks.append(future.result())
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        return _build_container(len(raw), chunk_size, chunk_count, encoded_chunks)

    def decode(self, container: BytesLike | None, executor: Optional[Executor] = None) -> bytes:
        """Decode all chunks sequentially or with an optional executor."""

        layout = _parse(container)
        if layout.total_length > _MAXIMUM_ARRAY_LENGTH:
            raise InvalidArgumentError(f"Seekable chunk decode length exceeds array limit: {layout.total_length}")
        result = bytearray(int(layout.total_length))
        if layout.chunk_count == 0:
            return bytes(result)
        if executor is None:
            for index in range(layout.chunk_count):
                decoded = self._decode_chunk(container, layout, index)
                raw_offset = index * layout.chunk_size
                result[raw_offset : raw_offset + len(decoded)] = decoded
        else:
            futures: List[Future[bytes]] = [
                executor.submit(self._decode_chunk, container, layout, index) for index in range(layout.chunk_count)
            ]
            try:
                for index, future in enumerate(futures):
                    decoded = future.result()
                    raw_offset = index * layout.chunk_size
                    result[raw_offset : raw_offset + len(decoded)] = decoded
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        return bytes(result)

    def decode_chunk(self, container: BytesLike | None, chunk_index: int) -> bytes:
        """Decode one independently encoded chunk at ``chunk_index``."""

        layout = _parse(container)
        return self._decode_chunk(container, layout, chunk_index)

    def chunk_count(self, container: BytesLike | None) -> int:
        return _parse(container).chunk_count

    def chunk_size(self, container: BytesLike | None) -> int:
        return _parse(container).chunk_size

    def total_length(self, container: BytesLike | None) -> int:
        return _parse(container).total_length

    def _encode_single_chunk(self, data: bytes, chunk_index: int, chunk_size: int) -> bytes:
        raw_offset = chunk_index * chunk_size
        raw_length = min(chunk_size, len(data) - raw_offset)
        chunk = data[raw_offset : raw_offset + raw_length]
        output = ByteArrayBitOutputStream()
        self._delegate.encode_to(
            output,
            ByteArrayBitInputStream(chunk),
            raw_length,
        )
        return output.to_bytes()

    def _decode_chunk(self, container: BytesLike | None, layout: _Layout, chunk_index: int) -> bytes:
        if chunk_index < 0 or chunk_index >= layout.chunk_count:
            raise IndexOutOfBoundsError(
                f"Chunk index out of range. Index: {chunk_index} Chunk count: {layout.chunk_count}"
            )
        if container is None:
            raise InvalidArgumentError("Container must not be null.")
        buffer = memoryview(container).cast("B")
        encoded_offset_long = layout.payload_start + layout.offsets[chunk_index]
        encoded_length_long = layout.offsets[chunk_index + 1] - layout.offsets[chunk_index]
        if (
            encoded_offset_long < 0
            or encoded_offset_long > len(buffer)
            or encoded_length_long < 0
            or encoded_length_long > _MAXIMUM_ARRAY_LENGTH
            or encoded_offset_long + encoded_length_long > len(buffer)
        ):
            raise InvalidArgumentError("Seekable chunk offset table is invalid.")
        encoded_offset = int(encoded_offset_long)
        encoded_length = int(encoded_length_long)
        raw_length = _raw_chunk_length(layout.total_length, layout.chunk_size, layout.chunk_count, chunk_index)
        return self._decode_chunk_bytes(buffer, encoded_offset, encoded_length, raw_length)

    def _decode_chunk_bytes(
        self,
        encoded: BytesLike,
        encoded_offset: int,
        encoded_length: int,
        expected_raw_length: int,
    ) -> bytes:
        buffer = memoryview(encoded).cast("B")
        if (
            encoded_offset < 0
            or encoded_offset > len(buffer)
            or encoded_length < 0
            or encoded_offset + encoded_length > len(buffer)
        ):
            raise InvalidArgumentError("Seekable chunk offset table is invalid.")
        output = ByteArrayBitOutputStream()
        try:
            self._delegate.decode_from(
                ByteArrayBitInputStream(buffer, encoded_offset, encoded_length),
                output,
                expected_raw_length,
            )
        except InvalidStateError as exc:
            raise InvalidArgumentError("Truncated seekable chunk payload.") from exc
        decoded = output.to_bytes()
        if len(decoded) != expected_raw_length:
            raise InvalidArgumentError(
                f"Seekable chunk raw length mismatch. Expected: {expected_raw_length} Actual: {len(decoded)}"
            )
        return decoded


def _validate_magic(magic: BytesLike) -> None:
    buffer = memoryview(magic).cast("B")
    if len(buffer) < _MAGIC_BYTES or bytes(buffer[:_MAGIC_BYTES]) != _MAGIC:
        raise InvalidArgumentError("Invalid seekable chunk container magic.")


def _validate_header(chunk_size: int, chunk_count: int, total_length: int) -> None:
    if chunk_size <= 0:
        raise InvalidArgumentError(f"Chunk size must be positive: {chunk_size}")
    if chunk_count < 0:
        raise InvalidArgumentError(f"Chunk count must be non-negative: {chunk_count}")
    if total_length < 0:
        raise InvalidArgumentError(f"Total length must be non-negative: {total_length}")


def _validate_offsets(offsets: Sequence[int]) -> None:
    if not offsets or offsets[0] != 0:
        raise InvalidArgumentError("Seekable chunk offset table must start at zero.")
    for index in range(1, len(offsets)):
        if offsets[index] < offsets[index - 1]:
            raise InvalidArgumentError("Seekable chunk offsets must be non-decreasing.")
        length = offsets[index] - offsets[index - 1]
        if length > _MAXIMUM_ARRAY_LENGTH:
            raise InvalidArgumentError("Seekable chunk encoded length out of range.")


def _chunk_count_for(total_length: int, chunk_size: int) -> int:
    if chunk_size <= 0:
        raise InvalidArgumentError(f"Chunk size must be positive: {chunk_size}")
    if total_length == 0:
        return 0
    count = total_length // chunk_size + (0 if total_length % chunk_size == 0 else 1)
    if count > _MAXIMUM_ARRAY_LENGTH:
        raise InvalidArgumentError(f"Seekable chunk count exceeds array limit: {count}")
    return int(count)


def _raw_chunk_length(total_length: int, chunk_size: int, chunk_count: int, index: int) -> int:
    if index < chunk_count - 1:
        return chunk_size
    return int(total_length - (chunk_count - 1) * chunk_size)


def _build_container(
    total_length: int,
    chunk_size: int,
    chunk_count: int,
    encoded_chunks: Sequence[bytes],
) -> bytes:
    table_bytes = (chunk_count + 1) * _OFFSET_BYTES
    total_bytes = _HEADER_BYTES + table_bytes + sum(len(chunk) for chunk in encoded_chunks)
    if total_bytes > _MAXIMUM_ARRAY_LENGTH:
        raise InvalidArgumentError(f"Seekable chunk container exceeds array limit: {total_bytes}")
    container = bytearray()
    container.extend(_MAGIC)
    container.append(_VERSION)
    container.extend(chunk_size.to_bytes(BYTES_IN_AN_INT, "big", signed=True))
    container.extend(chunk_count.to_bytes(BYTES_IN_AN_INT, "big", signed=True))
    container.extend(total_length.to_bytes(BYTES_IN_A_LONG, "big", signed=True))
    offset = 0
    for index in range(chunk_count + 1):
        container.extend(offset.to_bytes(BYTES_IN_A_LONG, "big", signed=True))
        if index < chunk_count:
            offset += len(encoded_chunks[index])
    for chunk in encoded_chunks:
        container.extend(chunk)
    return bytes(container)


def _parse(container: BytesLike | None) -> _Layout:
    if container is None:
        raise InvalidArgumentError("Container must not be null.")
    buffer = memoryview(container).cast("B")
    if len(buffer) < _HEADER_BYTES:
        raise InvalidArgumentError("Truncated seekable chunk container header.")
    _validate_magic(buffer[:_MAGIC_BYTES])
    version = int(buffer[_MAGIC_BYTES]) & 0xFF
    if version != _VERSION:
        raise InvalidArgumentError(f"Unsupported seekable chunk container version: {version}")
    position = _MAGIC_BYTES + _VERSION_BYTES
    chunk_size = _read_int(buffer, position)
    position += BYTES_IN_AN_INT
    chunk_count = _read_int(buffer, position)
    position += BYTES_IN_AN_INT
    total_length = _read_long(buffer, position)
    position += BYTES_IN_A_LONG
    _validate_header(chunk_size, chunk_count, total_length)
    expected_chunk_count = _chunk_count_for(total_length, chunk_size)
    if chunk_count != expected_chunk_count:
        raise InvalidArgumentError("Seekable chunk count does not match container lengths.")
    table_bytes = (chunk_count + 1) * _OFFSET_BYTES
    payload_start = _HEADER_BYTES + table_bytes
    if payload_start > len(buffer):
        raise InvalidArgumentError("Truncated seekable chunk offset table.")
    offsets: List[int] = []
    for _ in range(chunk_count + 1):
        offsets.append(_read_long(buffer, position))
        position += _OFFSET_BYTES
    _validate_offsets(offsets)
    if offsets[chunk_count] > len(buffer) - payload_start:
        raise InvalidArgumentError("Truncated seekable chunk payload.")
    if payload_start + offsets[chunk_count] != len(buffer):
        raise InvalidArgumentError("Seekable chunk container has trailing bytes.")
    return _Layout(
        chunk_size=chunk_size,
        chunk_count=chunk_count,
        total_length=total_length,
        payload_start=payload_start,
        offsets=tuple(offsets),
    )


def _read_int(source: memoryview, offset: int) -> int:
    end = offset + BYTES_IN_AN_INT
    if end > len(source):
        raise InvalidArgumentError("Truncated seekable chunk container header.")
    return int.from_bytes(source[offset:end], "big", signed=True)


def _read_long(source: memoryview, offset: int) -> int:
    end = offset + BYTES_IN_A_LONG
    if end > len(source):
        raise InvalidArgumentError("Truncated seekable chunk container header.")
    return int.from_bytes(source[offset:end], "big", signed=True)


def _read_int_from_stream(input_stream: BitInputStream) -> int:
    value = 0
    for _ in range(BYTES_IN_AN_INT):
        value = (value << 8) | (input_stream.read_byte() & 0xFF)
    if value >= 1 << 31:
        value -= 1 << 32
    return value


def _read_long_from_stream(input_stream: BitInputStream) -> int:
    value = 0
    for _ in range(BYTES_IN_A_LONG):
        value = (value << 8) | (input_stream.read_byte() & 0xFF)
    if value >= 1 << 63:
        value -= 1 << 64
    return value


Hint = SeekableChunkHint
