"""Shared header, dictionary-prefix and verification logic for RFC 9842 codecs."""

from __future__ import annotations

from dcp.entities.bit import Bit, BitStreamCodec
from dcp.entities.codes.dictionary.shared_dictionary_hint import SharedDictionaryHint
from dcp.entities.integrity import Sha256
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import ByteArrayBitOutputStream


class PrefixedBitInputStream(BitInputStream):
    """Read a fixed byte prefix before continuing with another bit input stream."""

    def __init__(self, prefix: bytes, remainder: BitInputStream) -> None:
        self._prefix = prefix
        self._prefix_byte = 0
        self._prefix_bit = 0
        self._remainder = remainder

    def read_bit(self) -> Bit:
        if self._prefix_byte < len(self._prefix):
            bit = (self._prefix[self._prefix_byte] >> (7 - self._prefix_bit)) & 1
            self._prefix_bit += 1
            if self._prefix_bit == 8:
                self._prefix_bit = 0
                self._prefix_byte += 1
            return Bit.TRUE if bit else Bit.FALSE
        return self._remainder.read_bit()

    def read_byte(self) -> int:
        if self._prefix_bit == 0 and self._prefix_byte < len(self._prefix):
            value = self._prefix[self._prefix_byte]
            self._prefix_byte += 1
            return value
        if self._prefix_byte < len(self._prefix):
            value = 0
            for _ in range(8):
                value = (value << 1) | int(self.read_bit())
            return value
        return self._remainder.read_byte()

    def read_bytes(self, count: int) -> bytes:
        if count < 0:
            raise InvalidArgumentError(f"Negative byte count: {count}")
        remaining = count
        result = bytearray()
        if self._prefix_bit == 0 and self._prefix_byte < len(self._prefix):
            prefix_copy = min(len(self._prefix) - self._prefix_byte, remaining)
            result.extend(self._prefix[self._prefix_byte : self._prefix_byte + prefix_copy])
            self._prefix_byte += prefix_copy
            remaining -= prefix_copy
        while remaining > 0 and self._prefix_byte < len(self._prefix):
            result.append(self.read_byte())
            remaining -= 1
        if remaining > 0:
            result.extend(self._remainder.read_bytes(remaining))
        return bytes(result)


class DictionaryCodecSupport:
    """Encode and decode dictionary-prefixed payloads with magic and digest checks."""

    @staticmethod
    def encode(
        output: BitOutputStream | None,
        input: BitInputStream | None,
        hint: SharedDictionaryHint | None,
        delegate: BitStreamCodec[int | None],
        magic: bytes,
    ) -> None:
        if output is None or input is None:
            raise InvalidArgumentError("Output and input streams must not be null.")
        if hint is None:
            raise InvalidArgumentError("Shared-dictionary hint must not be null.")
        total_length = hint.total_length
        output.write_bytes(magic)
        output.write_bytes(hint.digest)
        prefixed = PrefixedBitInputStream(hint.dictionary, input)
        delegate.encode_to(output, prefixed, total_length)

    @staticmethod
    def decode(
        input: BitInputStream | None,
        output: BitOutputStream | None,
        hint: SharedDictionaryHint | None,
        delegate: BitStreamCodec[int | None],
        magic: bytes,
    ) -> None:
        if input is None or output is None:
            raise InvalidArgumentError("Input and output streams must not be null.")
        if hint is None:
            raise InvalidArgumentError("Shared-dictionary hint must not be null.")
        actual_magic = input.read_bytes(len(magic))
        if actual_magic != magic:
            raise InvalidArgumentError("Invalid shared-dictionary stream magic.")
        digest = input.read_bytes(Sha256.DIGEST_BYTES)
        if not Sha256.matches(hint.digest, digest):
            raise InvalidArgumentError("Shared-dictionary SHA-256 digest mismatch.")
        total_length = hint.total_length
        decoded_output = ByteArrayBitOutputStream()
        delegate.decode_from(input, decoded_output, total_length)
        decoded = decoded_output.to_bytes()
        dictionary = hint.dictionary
        if len(decoded) < len(dictionary):
            raise InvalidArgumentError("Shared-dictionary decoded prefix is truncated.")
        if decoded[: len(dictionary)] != dictionary:
            raise InvalidArgumentError("Shared-dictionary decoded prefix does not match.")
        content_length = len(decoded) - len(dictionary)
        if content_length != hint.content_length:
            raise InvalidArgumentError(
                f"Shared-dictionary content length mismatch. Expected: {hint.content_length} Actual: {content_length}"
            )
        output.write_bytes(decoded[len(dictionary) :])
