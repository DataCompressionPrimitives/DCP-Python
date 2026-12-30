"""Immutable hint for RFC 9842 shared-dictionary codecs."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.entities.integrity import Sha256
from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike

_LONG_MAX = (1 << 63) - 1


@dataclass(frozen=True, init=False)
class SharedDictionaryHint:
    """Immutable dictionary bytes, logical content length and SHA-256 digest."""

    _dictionary: bytes
    _digest: bytes
    _content_length: int

    def __init__(self, dictionary: BytesLike | None, content_length: int) -> None:
        if dictionary is None:
            raise InvalidArgumentError("Dictionary must not be null.")
        if content_length < 0:
            raise InvalidArgumentError(f"Content length must be non-negative: {content_length}")
        if content_length > _LONG_MAX:
            raise InvalidArgumentError(f"Content length exceeds signed 64-bit range: {content_length}")
        data = bytes(dictionary)
        object.__setattr__(self, "_dictionary", data)
        object.__setattr__(self, "_digest", Sha256.digest(data))
        object.__setattr__(self, "_content_length", content_length)

    @property
    def dictionary(self) -> bytes:
        return self._dictionary

    @property
    def content_length(self) -> int:
        return self._content_length

    @property
    def digest(self) -> bytes:
        return self._digest

    @property
    def total_length(self) -> int:
        total = len(self._dictionary) + self._content_length
        if total > _LONG_MAX:
            raise InvalidArgumentError("Shared-dictionary total length out of range.")
        return total
