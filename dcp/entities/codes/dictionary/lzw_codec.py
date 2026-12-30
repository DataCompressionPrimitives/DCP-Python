"""Lempel-Ziv-Welch (LZW) codec for byte streams with 12-bit fixed width codes."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_CODE_BITS = 12
_CLEAR_CODE = 256
_END_CODE = 257
_FIRST_CODE = 258
_MAXIMUM_CODE = 1 << _CODE_BITS


class LzwCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Encode and decode byte streams with a 12-bit LZW dictionary."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "LZW")
        if length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input, length)
        dictionary = {bytes([value]): value for value in range(256)}
        next_code = _FIRST_CODE
        current_code = -1
        phrase = bytearray()
        for value in data:
            phrase.append(value)
            found = dictionary.get(bytes(phrase), -1)
            if found >= 0:
                current_code = found
                continue
            self._write_code(output, current_code)
            if next_code < _MAXIMUM_CODE:
                dictionary[bytes(phrase)] = next_code
                next_code += 1
            else:
                self._write_code(output, _CLEAR_CODE)
                dictionary = {bytes([value_iter]): value_iter for value_iter in range(256)}
                next_code = _FIRST_CODE
            phrase = bytearray([value])
            current_code = value
        if phrase:
            self._write_code(output, current_code)
        self._write_code(output, _END_CODE)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "LZW")
        if length == 0:
            return
        dictionary: list[bytes | None] = [bytes([value]) for value in range(256)]
        dictionary.extend([None, None])
        next_code = _FIRST_CODE
        previous_code = -1
        produced = 0
        while True:
            code = self._read_code(input)
            if code == _CLEAR_CODE:
                dictionary = [bytes([value]) for value in range(256)]
                dictionary.extend([None, None])
                next_code = _FIRST_CODE
                previous_code = -1
                continue
            if code == _END_CODE:
                break
            if code < 0 or code > next_code:
                raise InvalidArgumentError(f"Invalid LZW code: {code}")
            entry: bytes
            existing = dictionary[code] if code < len(dictionary) else None
            if existing is not None:
                entry = existing
            elif code == next_code and previous_code >= 0:
                previous = dictionary[previous_code]
                if previous is None:
                    raise InvalidArgumentError(f"Invalid LZW dictionary code: {code}")
                entry = previous + bytes([previous[0]])
            else:
                raise InvalidArgumentError(f"Invalid LZW dictionary code: {code}")
            if produced + len(entry) > length:
                raise InvalidArgumentError("LZW output exceeds hinted length.")
            output.write_bytes(entry)
            produced += len(entry)
            if previous_code >= 0 and next_code < _MAXIMUM_CODE:
                previous = dictionary[previous_code]
                if previous is None:
                    raise InvalidArgumentError(f"Invalid LZW dictionary code: {previous_code}")
                added = previous + bytes([entry[0]])
                if len(dictionary) > next_code:
                    dictionary[next_code] = added
                else:
                    dictionary.append(added)
                next_code += 1
            previous_code = code
        if produced != length:
            raise InvalidArgumentError(f"LZW length mismatch. Hint: {length} Actual: {produced}")

    @staticmethod
    def _write_code(output: BitOutputStream, code: int) -> None:
        BitStreamCodecSupport.write_unsigned(output, code, _CODE_BITS)

    @staticmethod
    def _read_code(input: BitInputStream) -> int:
        return BitStreamCodecSupport.read_unsigned(input, _CODE_BITS)
