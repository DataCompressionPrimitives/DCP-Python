"""FT8/FT4 77-bit source payload plus 14-bit CRC framing."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.integrity import Crc
from dcp.errors import InvalidArgumentError

PAYLOAD_BITS = 77
CRC_BITS = 14
MESSAGE_BITS = PAYLOAD_BITS + CRC_BITS
_CRC_ZERO_PADDING_BITS = 5
_CRC_ZERO_PADDED_BITS = PAYLOAD_BITS + _CRC_ZERO_PADDING_BITS
_MOST_SIGNIFICANT_BIT = 0x80


class Ft8CrcFrame:
    """CRC-14 framing for FT8/FT4 source payloads."""

    PAYLOAD_BITS = PAYLOAD_BITS
    CRC_BITS = CRC_BITS
    MESSAGE_BITS = MESSAGE_BITS

    @staticmethod
    def compute_crc(payload_bits: Sequence[bool]) -> int:
        if payload_bits is None or len(payload_bits) != PAYLOAD_BITS:
            raise InvalidArgumentError("FT8 payload must contain 77 bits.")
        padded = bytearray((_CRC_ZERO_PADDED_BITS + 7) // 8)
        for bit in range(PAYLOAD_BITS):
            if payload_bits[bit]:
                padded[bit // 8] |= _MOST_SIGNIFICANT_BIT >> (bit % 8)
        return Crc.ft8().compute_bits(bytes(padded), _CRC_ZERO_PADDED_BITS)

    @staticmethod
    def append_crc(payload_bits: Sequence[bool]) -> list[bool]:
        crc = Ft8CrcFrame.compute_crc(payload_bits)
        message = [bool(payload_bits[bit]) for bit in range(PAYLOAD_BITS)]
        for bit in range(CRC_BITS):
            message.append(((crc >> (CRC_BITS - 1 - bit)) & 1) != 0)
        return message

    @staticmethod
    def verify(message_bits: Sequence[bool]) -> bool:
        if message_bits is None or len(message_bits) != MESSAGE_BITS:
            raise InvalidArgumentError("FT8 message must contain 91 bits.")
        payload = [bool(message_bits[bit]) for bit in range(PAYLOAD_BITS)]
        crc = Ft8CrcFrame.compute_crc(payload)
        for bit in range(CRC_BITS):
            expected = ((crc >> (CRC_BITS - 1 - bit)) & 1) != 0
            if bool(message_bits[PAYLOAD_BITS + bit]) != expected:
                return False
        return True
