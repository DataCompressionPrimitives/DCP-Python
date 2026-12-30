"""APRS Base-91 telemetry and coordinate digit encoding."""

from __future__ import annotations

from dcp.errors import InvalidArgumentError

_BASE = 91
_MINIMUM_CHAR = 33
_MAXIMUM_CHAR = 123
_LONG_MAX_VALUE = (1 << 63) - 1


class AprsBase91:
    """Encode and decode unsigned integers as ASCII 33..123 Base-91 digits."""

    BASE = _BASE
    MINIMUM_CHAR = _MINIMUM_CHAR
    MAXIMUM_CHAR = _MAXIMUM_CHAR

    @staticmethod
    def encode(value: int, digits: int) -> str:
        if value < 0:
            raise InvalidArgumentError("Base-91 value must be non-negative.")
        if digits < 1 or digits > 10:
            raise InvalidArgumentError("Base-91 digits must be in range 1-10.")
        maximum = 1
        for _ in range(digits):
            if maximum > _LONG_MAX_VALUE // _BASE:
                raise InvalidArgumentError("Base-91 digit count is too large.")
            maximum *= _BASE
        if value >= maximum:
            raise InvalidArgumentError("Value does not fit in requested Base-91 digits.")
        characters = ["!"] * digits
        remaining = value
        for index in range(digits - 1, -1, -1):
            characters[index] = chr(_MINIMUM_CHAR + (remaining % _BASE))
            remaining //= _BASE
        return "".join(characters)

    @staticmethod
    def decode(text: str) -> int:
        if text is None or len(text) == 0:
            raise InvalidArgumentError("Base-91 text must not be null or empty.")
        if len(text) > 10:
            raise InvalidArgumentError("Base-91 text is too long.")
        value = 0
        for character in text:
            code = ord(character)
            if code < _MINIMUM_CHAR or code > _MAXIMUM_CHAR:
                raise InvalidArgumentError(f"Invalid Base-91 character: {code}")
            digit = code - _MINIMUM_CHAR
            if value > (_LONG_MAX_VALUE - digit) // _BASE:
                raise InvalidArgumentError("Base-91 value overflows long.")
            value = value * _BASE + digit
        return value
