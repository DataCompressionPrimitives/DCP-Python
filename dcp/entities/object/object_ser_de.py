"""Self-describing SerDe for Pythonic scalar object values."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodecSupport
from dcp.entities.constants import BITS_IN_A_BYTE, BITS_IN_A_LONG, BITS_IN_AN_INT
from dcp.entities.primitives import (
    BigInteger,
    Boolean,
    Decimal,
    Integer,
    UnsignedInteger,
)
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_TAG_NULL = 0
_TAG_BOOLEAN = 1
_TAG_INTEGER = 2
_TAG_LONG = 3
_TAG_DOUBLE = 4
_TAG_STRING = 5
_TAG_BYTES = 6
_LONG_VALUE_BITS = BITS_IN_A_LONG + 1
_INT_MIN = -(1 << 31)
_INT_MAX = (1 << 31) - 1
_LONG_MIN = -(1 << 63)
_LONG_MAX = (1 << 63) - 1
_MAXIMUM_LENGTH = (1 << 31) - 1


class ObjectSerDe:
    """Encode and decode None, bool, int, float, str and bytes values."""

    @staticmethod
    def write_to(bit_output_stream: BitOutputStream, value: object) -> None:
        try:
            ObjectSerDe._encode_value(bit_output_stream, value)
        except InvalidArgumentError:
            raise
        except Exception as exception:
            raise InvalidArgumentError("Unable to encode object.") from exception

    @staticmethod
    def _encode_value(bit_output_stream: BitOutputStream, value: object) -> None:
        if value is None:
            UnsignedInteger(_TAG_NULL, BITS_IN_A_BYTE).write_to(bit_output_stream)
            return
        if isinstance(value, bool):
            UnsignedInteger(_TAG_BOOLEAN, BITS_IN_A_BYTE).write_to(bit_output_stream)
            Boolean(value).write_to(bit_output_stream)
            return
        if isinstance(value, int):
            if _INT_MIN <= value <= _INT_MAX:
                UnsignedInteger(_TAG_INTEGER, BITS_IN_A_BYTE).write_to(bit_output_stream)
                Integer(value, BITS_IN_AN_INT + 1).write_to(bit_output_stream)
                return
            if _LONG_MIN <= value <= _LONG_MAX:
                UnsignedInteger(_TAG_LONG, BITS_IN_A_BYTE).write_to(bit_output_stream)
                BigInteger(value, _LONG_VALUE_BITS).write_to(bit_output_stream)
                return
            raise InvalidArgumentError(f"Integer value out of range: {value}")
        if isinstance(value, float):
            UnsignedInteger(_TAG_DOUBLE, BITS_IN_A_BYTE).write_to(bit_output_stream)
            Decimal(value).write_to(bit_output_stream)
            return
        if isinstance(value, str):
            encoded = value.encode("utf-8")
            UnsignedInteger(_TAG_STRING, BITS_IN_A_BYTE).write_to(bit_output_stream)
            UnsignedInteger(len(encoded), BITS_IN_AN_INT).write_to(bit_output_stream)
            BitStreamCodecSupport.write_bytes(bit_output_stream, encoded)
            return
        if isinstance(value, (bytes, bytearray, memoryview)):
            encoded_bytes = bytes(value)
            UnsignedInteger(_TAG_BYTES, BITS_IN_A_BYTE).write_to(bit_output_stream)
            UnsignedInteger(len(encoded_bytes), BITS_IN_AN_INT).write_to(bit_output_stream)
            BitStreamCodecSupport.write_bytes(bit_output_stream, encoded_bytes)
            return
        raise InvalidArgumentError(f"Unsupported object type: {type(value).__name__}")

    @staticmethod
    def read_from(bit_input_stream: BitInputStream) -> object:
        try:
            return ObjectSerDe._decode_value(bit_input_stream)
        except InvalidArgumentError:
            raise
        except Exception as exception:
            raise InvalidArgumentError("Encoded object truncated.") from exception

    @staticmethod
    def _decode_value(bit_input_stream: BitInputStream) -> object:
        tag = UnsignedInteger.read_from(bit_input_stream, BITS_IN_A_BYTE).value
        if tag == _TAG_NULL:
            return None
        if tag == _TAG_BOOLEAN:
            return Boolean.read_from(bit_input_stream).value
        if tag == _TAG_INTEGER:
            return Integer.read_from(bit_input_stream, BITS_IN_AN_INT + 1).value
        if tag == _TAG_LONG:
            decoded_long = BigInteger.read_from(bit_input_stream, _LONG_VALUE_BITS).value
            if decoded_long < _LONG_MIN or decoded_long > _LONG_MAX:
                raise InvalidArgumentError("Encoded object truncated.")
            return decoded_long
        if tag == _TAG_DOUBLE:
            return Decimal.read_from(bit_input_stream).double_value()
        if tag == _TAG_STRING or tag == _TAG_BYTES:
            length = UnsignedInteger.read_from(bit_input_stream, BITS_IN_AN_INT).value
            if length < 0 or length > _MAXIMUM_LENGTH:
                raise InvalidArgumentError(f"Length out of range: {length}")
            data = BitStreamCodecSupport.read_bytes(bit_input_stream, length)
            if tag == _TAG_STRING:
                return data.decode("utf-8", errors="replace")
            return data
        raise InvalidArgumentError(f"Unknown object tag: {tag}")


__all__ = ["ObjectSerDe"]
