"""Morse code codec for uppercase ASCII text."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_DOT = 1
_DASH = 2
_WORD_SPACE = 3
_END = 0

_LETTERS = (
    ".-",
    "-...",
    "-.-.",
    "-..",
    ".",
    "..-.",
    "--.",
    "....",
    "..",
    ".---",
    "-.-",
    ".-..",
    "--",
    "-.",
    "---",
    ".--.",
    "--.-",
    ".-.",
    "...",
    "-",
    "..-",
    "...-",
    ".--",
    "-..-",
    "-.--",
    "--..",
)
_DIGITS = (
    "-----",
    ".----",
    "..---",
    "...--",
    "....-",
    ".....",
    "-....",
    "--...",
    "---..",
    "----.",
)
_PUNCTUATION = {
    ".": ".-.-.-",
    ",": "--..--",
    "?": "..--..",
    "'": ".----.",
    "!": "-.-.--",
    "/": "-..-.",
    "(": "-.--.",
    ")": "-.--.-",
    "&": ".-...",
    ":": "---...",
    ";": "-.-.-.",
    "=": "-...-",
    "+": ".-.-.",
    "-": "-....-",
    "_": "..--.-",
    '"': ".-..-.",
    "$": "...-..-",
    "@": ".--.-.",
}


def _build_encode_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for index, code in enumerate(_LETTERS):
        table[chr(ord("A") + index)] = code
    for index, code in enumerate(_DIGITS):
        table[chr(ord("0") + index)] = code
    table.update(_PUNCTUATION)
    return table


_ENCODE_TABLE = _build_encode_table()
_DECODE_TABLE = {code: character for character, code in _ENCODE_TABLE.items()}


class MorseCodec(BitStreamCodec[int | None]):
    """Encode uppercase ASCII text as two-bit Morse tokens."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Morse")
        for _ in range(length):
            character = BitStreamCodecSupport.read_unsigned(input, 8)
            if character == ord(" "):
                self._write_token(output, _WORD_SPACE)
                continue
            morse = _ENCODE_TABLE.get(chr(character))
            if morse is None:
                raise InvalidArgumentError(f"Unsupported Morse character: '{chr(character)}'")
            for element in morse:
                self._write_token(output, _DOT if element == "." else _DASH)
            self._write_token(output, _END)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Morse")
        current: list[str] = []
        produced = 0
        while produced < length:
            token = BitStreamCodecSupport.read_unsigned(input, 2)
            if token == _DOT:
                current.append(".")
            elif token == _DASH:
                current.append("-")
            elif token == _END:
                if not current:
                    raise InvalidArgumentError("Empty Morse character code.")
                code = "".join(current)
                character = _DECODE_TABLE.get(code)
                if character is None:
                    raise InvalidArgumentError(f"Unknown Morse code: {code}")
                BitStreamCodecSupport.write_unsigned(output, ord(character), 8)
                current.clear()
                produced += 1
            elif token == _WORD_SPACE:
                if current:
                    raise InvalidArgumentError("Word space inside Morse character.")
                BitStreamCodecSupport.write_unsigned(output, ord(" "), 8)
                produced += 1
            else:
                raise InvalidArgumentError(f"Unknown Morse token: {token}")

    @staticmethod
    def _write_token(output: BitOutputStream, token: int) -> None:
        BitStreamCodecSupport.write_unsigned(output, token, 2)
