"""Smaz-style dictionary codec for short text strings."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_LITERAL_ESCAPE = 254
_MAXIMUM_LITERAL_RUN = 255
_ENTRIES = (
    "the ",
    "and ",
    "ing",
    "ion",
    "tion",
    " that",
    " of",
    " to",
    " in",
    " a",
    " is",
    " for",
    " on",
    " with",
    " as",
    " by",
    " at",
    "this",
    "be",
    "or",
    "an",
    "er",
    "in",
    "re",
    "on",
    "at",
    "en",
    "nd",
    "ti",
    "es",
    "te",
    "al",
    "ar",
    "st",
    "it",
    "le",
    "is",
    "ou",
    "it",
    "he",
    "se",
    "ha",
    "as",
    "to",
    "of",
    "th",
    "e ",
    "s ",
    "d ",
    "n ",
    "r ",
    "t ",
    "y ",
    "data",
    "compress",
    "primitive",
    "string",
    "code",
    "common",
    "shared",
    "header",
)
_DICTIONARY = tuple(entry.encode("utf-8") for entry in _ENTRIES)


class SmazCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Encode text using a built-in dictionary and literal runs."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Smaz")
        data = BitStreamCodecSupport.read_bytes(input, length)
        self._encode_records(output, data)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Smaz")
        produced = 0
        while produced < length:
            code = BitStreamCodecSupport.read_unsigned(input, 8)
            if code < len(_DICTIONARY):
                entry = _DICTIONARY[code]
                if produced + len(entry) > length:
                    raise InvalidArgumentError("Smaz dictionary entry exceeds hinted output.")
                output.write_bytes(entry)
                produced += len(entry)
            elif code == _LITERAL_ESCAPE:
                run_length = BitStreamCodecSupport.read_unsigned(input, 8)
                if produced + run_length > length:
                    raise InvalidArgumentError("Smaz literal exceeds hinted output.")
                literal = BitStreamCodecSupport.read_bytes(input, run_length)
                output.write_bytes(literal)
                produced += run_length
            else:
                raise InvalidArgumentError(f"Unknown Smaz code: {code}")

    @classmethod
    def _encode_records(cls, output: BitOutputStream, data: bytes) -> None:
        position = 0
        while position < len(data):
            best_code = -1
            best_length = 0
            for code, entry in enumerate(_DICTIONARY):
                if len(entry) > best_length and cls._matches(data, position, entry):
                    best_code = code
                    best_length = len(entry)
            if best_code >= 0:
                BitStreamCodecSupport.write_unsigned(output, best_code, 8)
                position += best_length
            else:
                run_start = position
                run_length = 0
                while position < len(data) and run_length < _MAXIMUM_LITERAL_RUN:
                    if any(cls._matches(data, position, entry) for entry in _DICTIONARY):
                        break
                    position += 1
                    run_length += 1
                if run_length == 0:
                    run_length = 1
                    position += 1
                BitStreamCodecSupport.write_unsigned(output, _LITERAL_ESCAPE, 8)
                BitStreamCodecSupport.write_unsigned(output, run_length, 8)
                output.write_bytes(data[run_start : run_start + run_length])

    @staticmethod
    def _matches(data: bytes, position: int, entry: bytes) -> bool:
        if position + len(entry) > len(data):
            return False
        return data[position : position + len(entry)] == entry
