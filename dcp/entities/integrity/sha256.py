"""Pure-Python SHA-256 helpers for byte arrays and bounded bit streams."""

from __future__ import annotations

from typing import Optional

from dcp.entities.constants import BYTES_IN_A_BUFFER
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BytesLike

_MASK_32 = 0xFFFFFFFF
_MASK_64 = (1 << 64) - 1

_K = (
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
    0xE49B69C1,
    0xEFBE4786,
    0x0FC19DC6,
    0x240CA1CC,
    0x2DE92C6F,
    0x4A7484AA,
    0x5CB0A9DC,
    0x76F988DA,
    0x983E5152,
    0xA831C66D,
    0xB00327C8,
    0xBF597FC7,
    0xC6E00BF3,
    0xD5A79147,
    0x06CA6351,
    0x14292967,
    0x27B70A85,
    0x2E1B2138,
    0x4D2C6DFC,
    0x53380D13,
    0x650A7354,
    0x766A0ABB,
    0x81C2C92E,
    0x92722C85,
    0xA2BFE8A1,
    0xA81A664B,
    0xC24B8B70,
    0xC76C51A3,
    0xD192E819,
    0xD6990624,
    0xF40E3585,
    0x106AA070,
    0x19A4C116,
    0x1E376C08,
    0x2748774C,
    0x34B0BCB5,
    0x391C0CB3,
    0x4ED8AA4A,
    0x5B9CCA4F,
    0x682E6FF3,
    0x748F82EE,
    0x78A5636F,
    0x84C87814,
    0x8CC70208,
    0x90BEFFFA,
    0xA4506CEB,
    0xBEF9A3F7,
    0xC67178F2,
)

_INITIAL_STATE = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)


def _rotate_right(value: int, amount: int) -> int:
    return ((value >> amount) | (value << (32 - amount))) & _MASK_32


class _Sha256Hasher:
    def __init__(self) -> None:
        self._state = list(_INITIAL_STATE)
        self._buffer = bytearray()
        self._total_length = 0

    def update(self, data: BytesLike) -> None:
        chunk = bytes(memoryview(data).cast("B"))
        self._total_length += len(chunk)
        self._buffer.extend(chunk)
        while len(self._buffer) >= 64:
            block = bytes(self._buffer[:64])
            del self._buffer[:64]
            self._compress(block)

    def finalize(self) -> bytes:
        bit_length = (self._total_length * 8) & _MASK_64
        self._buffer.append(0x80)
        while len(self._buffer) % 64 != 56:
            self._buffer.append(0)
        self._buffer.extend(bit_length.to_bytes(8, "big"))
        while self._buffer:
            block = bytes(self._buffer[:64])
            del self._buffer[:64]
            self._compress(block)
        return b"".join(word.to_bytes(4, "big") for word in self._state)

    def _compress(self, block: bytes) -> None:
        w = [0] * 64
        for index in range(16):
            base = index * 4
            w[index] = int.from_bytes(block[base : base + 4], "big")
        for index in range(16, 64):
            s0 = _rotate_right(w[index - 15], 7) ^ _rotate_right(w[index - 15], 18) ^ (w[index - 15] >> 3)
            s1 = _rotate_right(w[index - 2], 17) ^ _rotate_right(w[index - 2], 19) ^ (w[index - 2] >> 10)
            w[index] = (w[index - 16] + s0 + w[index - 7] + s1) & _MASK_32

        a, b, c, d, e, f, g, h = self._state
        for index in range(64):
            s1 = _rotate_right(e, 6) ^ _rotate_right(e, 11) ^ _rotate_right(e, 25)
            ch = (e & f) ^ ((~e) & g)
            temp1 = (h + s1 + ch + _K[index] + w[index]) & _MASK_32
            s0 = _rotate_right(a, 2) ^ _rotate_right(a, 13) ^ _rotate_right(a, 22)
            maj = (a & b) ^ (a & c) ^ (b & c)
            temp2 = (s0 + maj) & _MASK_32

            h = g
            g = f
            f = e
            e = (d + temp1) & _MASK_32
            d = c
            c = b
            b = a
            a = (temp1 + temp2) & _MASK_32

        self._state[0] = (self._state[0] + a) & _MASK_32
        self._state[1] = (self._state[1] + b) & _MASK_32
        self._state[2] = (self._state[2] + c) & _MASK_32
        self._state[3] = (self._state[3] + d) & _MASK_32
        self._state[4] = (self._state[4] + e) & _MASK_32
        self._state[5] = (self._state[5] + f) & _MASK_32
        self._state[6] = (self._state[6] + g) & _MASK_32
        self._state[7] = (self._state[7] + h) & _MASK_32


class Sha256:
    """Stateless SHA-256 helpers for bytes and bounded bit streams."""

    DIGEST_BYTES = 32

    @staticmethod
    def digest(
        data: BytesLike | BitInputStream | None,
        offset: int = 0,
        length: Optional[int] = None,
    ) -> bytes:
        """Hash bytes, a byte range, or exactly ``offset``/``length`` stream bytes."""

        if data is None:
            raise InvalidArgumentError("Data must not be null.")
        if isinstance(data, BitInputStream):
            stream_length = length if length is not None else offset
            return Sha256.digest_stream(data, stream_length)
        if length is None:
            buffer = memoryview(data).cast("B")
            if offset < 0 or offset > len(buffer):
                raise IndexOutOfBoundsError(
                    f"Invalid SHA-256 range. Offset: {offset} Length: {len(buffer)} Size: {len(buffer)}"
                )
            return Sha256.digest_range(data, offset, len(buffer) - offset)
        return Sha256.digest_range(data, offset, length)

    @staticmethod
    def digest_range(
        data: BytesLike | None,
        offset: int,
        length: int,
    ) -> bytes:
        """Hash ``length`` bytes of ``data`` starting at ``offset``."""

        if data is None:
            raise InvalidArgumentError("Data must not be null.")
        buffer = memoryview(data).cast("B")
        if offset < 0 or length < 0 or offset > len(buffer) - length:
            raise IndexOutOfBoundsError(f"Invalid SHA-256 range. Offset: {offset} Length: {length} Size: {len(buffer)}")
        hasher = _Sha256Hasher()
        hasher.update(buffer[offset : offset + length])
        return hasher.finalize()

    @staticmethod
    def digest_stream(input_stream: BitInputStream | None, length: int) -> bytes:
        """Stream exactly ``length`` bytes from ``input_stream`` through SHA-256."""

        if input_stream is None:
            raise InvalidArgumentError("Input must not be null.")
        if length < 0:
            raise InvalidArgumentError(f"SHA-256 length must be non-negative: {length}")
        hasher = _Sha256Hasher()
        remaining = length
        while remaining > 0:
            chunk = min(BYTES_IN_A_BUFFER, remaining)
            try:
                data = input_stream.read_bytes(chunk)
            except InvalidStateError as exc:
                raise InvalidArgumentError("Truncated input for SHA-256.") from exc
            if len(data) < chunk:
                raise InvalidArgumentError("Truncated input for SHA-256.")
            hasher.update(data)
            remaining -= chunk
        return hasher.finalize()

    @staticmethod
    def hex(digest: BytesLike | None) -> str:
        """Return the lowercase hexadecimal form of ``digest``."""

        if digest is None:
            raise InvalidArgumentError("Digest must not be null.")
        return bytes(memoryview(digest).cast("B")).hex()

    @staticmethod
    def matches(expected: BytesLike | None, actual: BytesLike | None) -> bool:
        """Compare two digests in constant time for equal lengths."""

        if expected is None or actual is None:
            raise InvalidArgumentError("Digests must not be null.")
        expected_bytes = bytes(memoryview(expected).cast("B"))
        actual_bytes = bytes(memoryview(actual).cast("B"))
        if len(expected_bytes) != len(actual_bytes):
            return False
        difference = 0
        for left, right in zip(expected_bytes, actual_bytes):
            difference |= left ^ right
        return difference == 0
