"""Variable-name coded string codec."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.constants import BITS_IN_A_BYTE, BITS_IN_A_SHORT
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_RECORD_LITERAL = 0
_RECORD_NAME_DEFINITION = 1
_RECORD_NAME_REFERENCE = 2
_MAXIMUM_NAMES = 0xFFFF
_MAXIMUM_NAME_BYTES = 0xFFFF


class VariableNameCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Intern alphanumeric identifiers and emit definition or reference records."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Variable-name")
        data = BitStreamCodecSupport.read_bytes(input, length)
        self._encode_records(output, data)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "Variable-name")
        names: list[bytes] = []
        produced = 0
        while produced < length:
            record = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
            if record == _RECORD_LITERAL:
                value = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
                output.write_byte(value)
                produced += 1
            elif record == _RECORD_NAME_DEFINITION:
                name_length = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_SHORT)
                if produced + name_length > length:
                    raise InvalidArgumentError("Name definition exceeds hinted output length.")
                name = BitStreamCodecSupport.read_bytes(input, name_length)
                names.append(name)
                output.write_bytes(name)
                produced += name_length
            elif record == _RECORD_NAME_REFERENCE:
                index = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_SHORT)
                if index >= len(names):
                    raise InvalidArgumentError(f"Name reference out of range: {index}")
                name = names[index]
                if produced + len(name) > length:
                    raise InvalidArgumentError("Name reference exceeds hinted output length.")
                output.write_bytes(name)
                produced += len(name)
            else:
                raise InvalidArgumentError(f"Unknown record type: {record}")

    @classmethod
    def _encode_records(cls, output: BitOutputStream, data: bytes) -> None:
        names: dict[bytes, int] = {}
        position = 0
        while position < len(data):
            if cls._is_name_character(data[position]):
                end = position + 1
                while end < len(data) and cls._is_name_character(data[end]):
                    end += 1
                name = data[position:end]
                existing = names.get(name)
                if existing is not None:
                    BitStreamCodecSupport.write_unsigned(output, _RECORD_NAME_REFERENCE, BITS_IN_A_BYTE)
                    BitStreamCodecSupport.write_unsigned(output, existing, BITS_IN_A_SHORT)
                else:
                    code = len(names)
                    if code > _MAXIMUM_NAMES:
                        raise InvalidArgumentError("Too many variable names to encode.")
                    if len(name) > _MAXIMUM_NAME_BYTES:
                        raise InvalidArgumentError("Variable name too long.")
                    names[name] = code
                    BitStreamCodecSupport.write_unsigned(output, _RECORD_NAME_DEFINITION, BITS_IN_A_BYTE)
                    BitStreamCodecSupport.write_unsigned(output, len(name), BITS_IN_A_SHORT)
                    output.write_bytes(name)
                position = end
            else:
                BitStreamCodecSupport.write_unsigned(output, _RECORD_LITERAL, BITS_IN_A_BYTE)
                BitStreamCodecSupport.write_unsigned(output, data[position], BITS_IN_A_BYTE)
                position += 1

    @staticmethod
    def _is_name_character(value: int) -> bool:
        return (
            (ord("a") <= value <= ord("z"))
            or (ord("A") <= value <= ord("Z"))
            or (ord("0") <= value <= ord("9"))
            or value == ord("_")
        )
