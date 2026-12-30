"""Shared base for byte-oriented statistical codecs."""

from __future__ import annotations

from typing import Optional

from dcp.entities.bit import BitStreamCodec
from dcp.io import BytesLike
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream


class ByteCodec(BitStreamCodec[Optional[int]]):
    """A byte codec with convenience ``encode``/``decode`` helpers."""

    def encode(self, data: BytesLike, hint: Optional[int] = None) -> bytes:
        """Encode ``data``, defaulting the length hint to ``len(data)``."""

        raw = bytes(data)
        resolved_hint = len(raw) if hint is None else hint
        output = ByteArrayBitOutputStream()
        self.encode_to(output, ByteArrayBitInputStream(raw), resolved_hint)
        return output.to_bytes()

    def decode(self, data: BytesLike, hint: Optional[int] = None) -> bytes:
        """Decode ``data`` using the supplied length hint."""

        output = ByteArrayBitOutputStream()
        self.decode_from(ByteArrayBitInputStream(bytes(data)), output, hint)
        return output.to_bytes()


__all__ = ["ByteCodec"]
