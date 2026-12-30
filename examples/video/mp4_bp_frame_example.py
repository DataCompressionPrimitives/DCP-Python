"""MP4-style GOP example encoding I, P and bidirectional B frames."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.codes import LzCodec, RangeCodec
from dcp.entities.primitives import UnsignedInteger
from dcp.entities.specialized.motion_predictor import find_best_translation
from dcp.entities.specialized.motion_predictor import reconstruct as motion_reconstruct
from dcp.entities.specialized.motion_predictor import residual as motion_residual
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.example_streams import decode as decode_stream
from examples.example_streams import encode as encode_stream

WIDTH = 32
HEIGHT = 32
FRAME_SIZE = WIDTH * HEIGHT
TYPE_I = 0
TYPE_P = 1
TYPE_B = 2
MAGIC = b"DCPMP4BP\x01"
NONE = 0xFFFFFFFF


@dataclass(frozen=True)
class Mp4BpFrameSummary:
    """Summary of the MP4-style I/B/B/P GOP round trip."""

    frame_count: int
    raw_bytes: int
    encoded_bytes: int
    exact: bool


def _truncating_division(value: int, divisor: int) -> int:
    if value < 0:
        return -((-value) // divisor)
    return value // divisor


def _truncating_modulo(value: int, divisor: int) -> int:
    return value - _truncating_division(value, divisor) * divisor


def sample_frame(frame_index: int) -> bytes:
    """Synthesize one deterministic 32x32 test frame shifted by frame index."""

    frame = bytearray(FRAME_SIZE)
    shift_x = frame_index * 3
    shift_y = frame_index * 2
    for y in range(HEIGHT):
        for x in range(WIDTH):
            sx = x + shift_x
            sy = y + shift_y
            checker = (_truncating_division(sx, 8) + _truncating_division(sy, 8)) & 1
            if checker == 0:
                value = 40 + _truncating_modulo(sx * 3 + sy * 2, 120)
            else:
                value = 180 + _truncating_modulo(sx + sy, 50)
            frame[y * WIDTH + x] = value & 0xFF
    return bytes(frame)


def _write_header(
    output: ByteArrayBitOutputStream,
    display_index: int,
    frame_type: int,
    dx: int,
    dy: int,
    reference_selector: int,
    reference_a: int,
    reference_b: int,
    payload_length: int,
) -> None:
    UnsignedInteger(display_index, 32).write_to(output)
    UnsignedInteger(frame_type, 8).write_to(output)
    UnsignedInteger((dx + 128) & 0xFF, 8).write_to(output)
    UnsignedInteger((dy + 128) & 0xFF, 8).write_to(output)
    UnsignedInteger(reference_selector & 0xFF, 8).write_to(output)
    UnsignedInteger(reference_a & 0xFFFFFFFF, 32).write_to(output)
    UnsignedInteger(reference_b & 0xFFFFFFFF, 32).write_to(output)
    UnsignedInteger(payload_length, 32).write_to(output)


def _encode_i(
    frame: bytes,
    display_index: int,
    output: ByteArrayBitOutputStream,
) -> None:
    payload = encode_stream(LzCodec(), frame)
    _write_header(output, display_index, TYPE_I, 0, 0, 0, NONE, NONE, len(payload))
    output.write_bytes(payload)


def _encode_p(
    current: bytes,
    reference: bytes,
    reference_display_index: int,
    display_index: int,
    output: ByteArrayBitOutputStream,
) -> None:
    dx, dy = find_best_translation(reference, current, WIDTH, HEIGHT, 4)
    residual = motion_residual(reference, current, WIDTH, HEIGHT, dx, dy)
    payload = encode_stream(RangeCodec(), residual)
    _write_header(
        output,
        display_index,
        TYPE_P,
        dx,
        dy,
        0,
        reference_display_index,
        NONE,
        len(payload),
    )
    output.write_bytes(payload)


def _encode_b(
    current: bytes,
    past_reference: bytes,
    future_reference: bytes,
    past_index: int,
    future_index: int,
    display_index: int,
    output: ByteArrayBitOutputStream,
) -> None:
    past_dx, past_dy = find_best_translation(past_reference, current, WIDTH, HEIGHT, 4)
    future_dx, future_dy = find_best_translation(future_reference, current, WIDTH, HEIGHT, 4)
    past_residual = motion_residual(past_reference, current, WIDTH, HEIGHT, past_dx, past_dy)
    future_residual = motion_residual(future_reference, current, WIDTH, HEIGHT, future_dx, future_dy)
    use_past = _absolute_sum(past_residual) <= _absolute_sum(future_residual)
    dx, dy = (past_dx, past_dy) if use_past else (future_dx, future_dy)
    residual = past_residual if use_past else future_residual
    payload = encode_stream(RangeCodec(), residual)
    _write_header(
        output,
        display_index,
        TYPE_B,
        dx,
        dy,
        0 if use_past else 1,
        past_index,
        future_index,
        len(payload),
    )
    output.write_bytes(payload)


def _absolute_sum(values: bytes) -> int:
    total = 0
    for value in values:
        signed = value - 256 if value >= 128 else value
        total += abs(signed)
    return total


class Mp4BpFrameExample:
    """Encode and decode MP4-style I, B and P frame GOPs."""

    sample_frame = staticmethod(sample_frame)

    @staticmethod
    def encode(frames: Sequence[bytes]) -> bytes:
        if frames is None:
            raise InvalidArgumentError("Frames must not be null.")
        if len(frames) % 4 != 0:
            raise InvalidArgumentError("Expected whole four-frame GOPs (I, B, B, P).")
        for frame in frames:
            if frame is None or len(frame) != FRAME_SIZE:
                raise InvalidArgumentError("Invalid frame dimensions.")

        output = ByteArrayBitOutputStream()
        output.write_bytes(MAGIC)
        UnsignedInteger(WIDTH, 16).write_to(output)
        UnsignedInteger(HEIGHT, 16).write_to(output)
        UnsignedInteger(len(frames), 16).write_to(output)
        encoded_frame_count = 0
        for start in range(0, len(frames), 4):
            _encode_i(frames[start], start, output)
            _encode_p(frames[start + 3], frames[start], start, start + 3, output)
            _encode_b(
                frames[start + 1],
                frames[start],
                frames[start + 3],
                start,
                start + 3,
                start + 1,
                output,
            )
            _encode_b(
                frames[start + 2],
                frames[start],
                frames[start + 3],
                start,
                start + 3,
                start + 2,
                output,
            )
            encoded_frame_count += 4
        if encoded_frame_count != len(frames):
            raise InvalidStateError("Frame count mismatch.")
        return output.to_bytes()

    @staticmethod
    def decode(encoded: bytes) -> list[bytes]:
        if encoded is None or len(encoded) < len(MAGIC):
            raise InvalidArgumentError("Invalid MP4 BP example stream.")
        input_stream = ByteArrayBitInputStream(encoded)
        try:
            magic = input_stream.read_bytes(len(MAGIC))
            if magic != MAGIC:
                raise InvalidArgumentError("Invalid MP4 BP example stream.")
            width = UnsignedInteger.read_from(input_stream, 16).value
            height = UnsignedInteger.read_from(input_stream, 16).value
            frame_count = UnsignedInteger.read_from(input_stream, 16).value
            if width != WIDTH or height != HEIGHT:
                raise InvalidArgumentError("Unexpected frame dimensions.")
            decoded: list[bytes | None] = [None] * frame_count
            decoded_frames = 0
            while decoded_frames < frame_count:
                display_index = UnsignedInteger.read_from(input_stream, 32).value
                frame_type = UnsignedInteger.read_from(input_stream, 8).value
                dx = UnsignedInteger.read_from(input_stream, 8).value - 128
                dy = UnsignedInteger.read_from(input_stream, 8).value - 128
                selector = UnsignedInteger.read_from(input_stream, 8).value
                reference_a = UnsignedInteger.read_from(input_stream, 32).value
                reference_b = UnsignedInteger.read_from(input_stream, 32).value
                payload_length = UnsignedInteger.read_from(input_stream, 32).value
                if payload_length > 0x7FFFFFFF or payload_length > input_stream.available:
                    raise InvalidArgumentError("Invalid payload length.")
                payload = input_stream.read_bytes(payload_length)
                if frame_type == TYPE_I:
                    frame = decode_stream(LzCodec(), payload, FRAME_SIZE)
                else:
                    reference_index = (
                        reference_a if frame_type == TYPE_P else (reference_a if selector == 0 else reference_b)
                    )
                    if reference_index >= frame_count:
                        raise InvalidArgumentError("Reference frame index out of range.")
                    reference = decoded[reference_index]
                    if reference is None:
                        raise InvalidArgumentError("Reference frame has not been decoded yet.")
                    residual = decode_stream(RangeCodec(), payload, FRAME_SIZE)
                    frame = motion_reconstruct(reference, residual, WIDTH, HEIGHT, dx, dy)
                if display_index >= frame_count:
                    raise InvalidArgumentError("Display frame index out of range.")
                decoded[display_index] = frame
                decoded_frames += 1
            frames: list[bytes] = []
            for decoded_frame in decoded:
                if decoded_frame is None:
                    raise InvalidStateError("Incomplete decoded frame set.")
                frames.append(decoded_frame)
            return frames
        except InvalidStateError as exception:
            raise InvalidArgumentError("Invalid MP4 BP example stream.") from exception

    @staticmethod
    def run() -> Mp4BpFrameSummary:
        frames = [sample_frame(frame) for frame in range(8)]
        encoded = Mp4BpFrameExample.encode(frames)
        decoded = Mp4BpFrameExample.decode(encoded)
        exact = len(decoded) == len(frames)
        for index in range(len(frames)):
            if not exact:
                break
            exact = frames[index] == decoded[index]
        return Mp4BpFrameSummary(
            frame_count=len(frames),
            raw_bytes=len(frames) * FRAME_SIZE,
            encoded_bytes=len(encoded),
            exact=exact,
        )


encode = Mp4BpFrameExample.encode
decode = Mp4BpFrameExample.decode
run = Mp4BpFrameExample.run

__all__ = [
    "FRAME_SIZE",
    "HEIGHT",
    "MAGIC",
    "Mp4BpFrameExample",
    "Mp4BpFrameSummary",
    "NONE",
    "TYPE_B",
    "TYPE_I",
    "TYPE_P",
    "WIDTH",
    "decode",
    "encode",
    "run",
    "sample_frame",
]
