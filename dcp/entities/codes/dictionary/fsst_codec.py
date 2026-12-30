"""Small educational FSST-style static symbol-table codec."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_MAXIMUM_SYMBOL_LENGTH = 4
_MAXIMUM_DICTIONARY_SIZE = 255
_ESCAPE_CODE = 255


class FsstCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Train a compact symbol table and greedily substitute longest symbols."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        input_length = BitStreamCodecSupport.checked_int_length(hint, "FSST")
        if input_length == 0:
            return
        data = BitStreamCodecSupport.read_bytes(input, input_length)
        dictionary = self._train(data)
        code_by_symbol: dict[int, int] = {}
        output.write_byte(len(dictionary))
        for symbol_code, symbol in enumerate(dictionary):
            code_by_symbol[self._key_at(symbol, 0, len(symbol))] = symbol_code
            output.write_byte(len(symbol))
            output.write_bytes(symbol)
        position = 0
        while position < len(data):
            best_length = 0
            best_code = -1
            maximum_length = min(_MAXIMUM_SYMBOL_LENGTH, len(data) - position)
            for length in range(maximum_length, 0, -1):
                key = self._key_at(data, position, length)
                matched_code = code_by_symbol.get(key)
                if matched_code is not None:
                    best_length = length
                    best_code = matched_code
                    break
            if best_code >= 0:
                output.write_byte(best_code)
                position += best_length
            else:
                output.write_byte(_ESCAPE_CODE)
                output.write_byte(data[position])
                position += 1

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "FSST")
        if length == 0:
            return
        dictionary_size = input.read_byte() & 0xFF
        dictionary: list[bytes] = []
        for _ in range(dictionary_size):
            symbol_length = input.read_byte() & 0xFF
            if symbol_length < 1 or symbol_length > _MAXIMUM_SYMBOL_LENGTH:
                raise InvalidArgumentError(f"Invalid FSST symbol length: {symbol_length}")
            dictionary.append(BitStreamCodecSupport.read_bytes(input, symbol_length))
        produced = 0
        while produced < length:
            code = input.read_byte() & 0xFF
            if code == _ESCAPE_CODE:
                literal = input.read_byte() & 0xFF
                output.write_byte(literal)
                produced += 1
            elif code < dictionary_size:
                symbol = dictionary[code]
                if produced + len(symbol) > length:
                    raise InvalidArgumentError("FSST symbol exceeds hinted output.")
                output.write_bytes(symbol)
                produced += len(symbol)
            else:
                raise InvalidArgumentError(f"Invalid FSST symbol code: {code}")

    @staticmethod
    def _key_at(data: bytes, position: int, length: int) -> int:
        value = 0
        for index in range(length):
            value = (value << 8) | data[position + index]
        return (length << 32) | value

    @staticmethod
    def _bytes_for_key(key: int) -> bytes:
        length = key >> 32
        value = key & 0xFFFFFFFF
        symbol = bytearray(length)
        for index in range(length):
            symbol[index] = (value >> (8 * (length - 1 - index))) & 0xFF
        return bytes(symbol)

    @classmethod
    def _train(cls, data: bytes) -> list[bytes]:
        counts: dict[int, int] = {}
        for position in range(len(data)):
            maximum_length = min(_MAXIMUM_SYMBOL_LENGTH, len(data) - position)
            for length in range(1, maximum_length + 1):
                key = cls._key_at(data, position, length)
                counts[key] = counts.get(key, 0) + 1
        candidates = list(counts.keys())
        candidates.sort(key=lambda key: (counts[key] * (key >> 32), key), reverse=True)
        limit = min(_MAXIMUM_DICTIONARY_SIZE, len(candidates))
        return [cls._bytes_for_key(candidates[index]) for index in range(limit)]
