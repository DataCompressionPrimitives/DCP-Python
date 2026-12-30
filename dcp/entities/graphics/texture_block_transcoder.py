"""Intermediate block-texture endpoint/selector representation with format headers."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

from dcp.errors import InvalidArgumentError


class Format(IntEnum):
    """Target texture block family."""

    BC7 = 1
    ASTC = 2
    ETC2 = 3

    @property
    def tag(self) -> int:
        return int(self)


class TextureBlockTranscoder:
    """Intermediate RGB565 endpoint and selector block with transcoding headers."""

    def __init__(self, endpoint0: int, endpoint1: int, selectors: Sequence[int]) -> None:
        if (endpoint0 & ~0xFFFF) != 0 or (endpoint1 & ~0xFFFF) != 0:
            raise InvalidArgumentError("RGB565 endpoints must fit in 16 bits.")
        if selectors is None or len(selectors) != 16:
            raise InvalidArgumentError("Texture block requires 16 selectors.")
        copied: list[int] = []
        for selector in selectors:
            if selector < 0 or selector > 3:
                raise InvalidArgumentError("Selectors must be in range 0-3.")
            copied.append(int(selector))
        self._endpoint0 = int(endpoint0)
        self._endpoint1 = int(endpoint1)
        self._selectors = tuple(copied)

    @property
    def endpoint0(self) -> int:
        return self._endpoint0

    @property
    def endpoint1(self) -> int:
        return self._endpoint1

    @property
    def selectors(self) -> tuple[int, ...]:
        return self._selectors

    def transcode(self, format: Format) -> bytes:
        if format is None:
            raise InvalidArgumentError("Format must not be null.")
        payload = bytearray(9)
        payload[0] = format.tag
        payload[1] = (self._endpoint0 >> 8) & 0xFF
        payload[2] = self._endpoint0 & 0xFF
        payload[3] = (self._endpoint1 >> 8) & 0xFF
        payload[4] = self._endpoint1 & 0xFF
        packed = 0
        for index, selector in enumerate(self._selectors):
            packed |= selector << (index * 2)
        payload[5] = (packed >> 24) & 0xFF
        payload[6] = (packed >> 16) & 0xFF
        payload[7] = (packed >> 8) & 0xFF
        payload[8] = packed & 0xFF
        return bytes(payload)

    @classmethod
    def from_transcoded(cls, payload: bytes | bytearray | memoryview) -> "TextureBlockTranscoder":
        if payload is None or len(payload) != 9:
            raise InvalidArgumentError("Transcoded texture block must contain 9 bytes.")
        data = bytes(payload)
        tag = data[0] & 0xFF
        if tag < 1 or tag > 3:
            raise InvalidArgumentError(f"Unknown texture block format tag: {tag}")
        e0 = ((data[1] & 0xFF) << 8) | (data[2] & 0xFF)
        e1 = ((data[3] & 0xFF) << 8) | (data[4] & 0xFF)
        packed = ((data[5] & 0xFF) << 24) | ((data[6] & 0xFF) << 16) | ((data[7] & 0xFF) << 8) | (data[8] & 0xFF)
        selectors = [(packed >> (index * 2)) & 3 for index in range(16)]
        return cls(e0, e1, selectors)


TextureBlockTranscoder.Format = Format  # type: ignore[attr-defined]
