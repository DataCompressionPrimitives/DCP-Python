"""HTTP header and rolling-hash helpers for RFC 9842 shared dictionaries."""

from __future__ import annotations

import base64
import binascii

from dcp.entities.integrity import Sha256
from dcp.entities.specialized.rolling_hash import RollingHash
from dcp.errors import InvalidArgumentError
from dcp.io import BytesLike

_ASCII_TRIM = "".join(chr(code) for code in range(0x21))


class DictionaryTransportSupport:
    """Format, match and estimate shared-dictionary HTTP transport headers."""

    @staticmethod
    def available_dictionary_header(dictionary: BytesLike | None) -> str:
        if dictionary is None:
            raise InvalidArgumentError("Dictionary must not be null.")
        encoded = base64.b64encode(Sha256.digest(dictionary)).decode("ascii")
        return ":" + encoded + ":"

    @staticmethod
    def matches_available_dictionary(
        available_dictionary_header: str | None,
        dictionary: BytesLike | None,
    ) -> bool:
        if available_dictionary_header is None or dictionary is None:
            raise InvalidArgumentError("Header and dictionary must not be null.")
        trimmed = available_dictionary_header.strip(_ASCII_TRIM)
        if len(trimmed) < 2 or trimmed[0] != ":" or trimmed[-1] != ":":
            return False
        encoded = trimmed[1:-1]
        try:
            advertised = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            if "=" in encoded or len(encoded) % 4 not in (2, 3):
                return False
            try:
                advertised = base64.b64decode(
                    encoded + "=" * (4 - len(encoded) % 4),
                    validate=True,
                )
            except (binascii.Error, ValueError):
                return False
        return Sha256.matches(Sha256.digest(dictionary), advertised)

    @staticmethod
    def use_as_dictionary_header(match_pattern: str | None) -> str:
        if match_pattern is None or match_pattern == "":
            raise InvalidArgumentError("Match pattern must not be null or empty.")
        if '"' in match_pattern:
            raise InvalidArgumentError("Match pattern must not contain quotes.")
        return 'match="' + match_pattern + '"'

    @staticmethod
    def use_as_dictionary_matches(
        use_as_dictionary_header: str | None,
        request_path: str | None,
    ) -> bool:
        if use_as_dictionary_header is None or request_path is None:
            raise InvalidArgumentError("Header and request path must not be null.")
        pattern = DictionaryTransportSupport._parse_match(use_as_dictionary_header)
        if pattern is None:
            return False
        if pattern.endswith("*"):
            return request_path.startswith(pattern[:-1])
        return request_path == pattern

    @staticmethod
    def dictionary_match_ratio(dictionary: BytesLike | None, content: BytesLike | None) -> float:
        if dictionary is None or content is None:
            raise InvalidArgumentError("Dictionary and content must not be null.")
        dictionary_bytes = bytes(dictionary)
        content_bytes = bytes(content)
        window_size = 32
        if len(dictionary_bytes) < window_size or len(content_bytes) < window_size:
            return 0.0
        dictionary_hashes: set[int] = set()
        rolling = RollingHash(window_size, 257)
        for index in range(window_size):
            rolling.append(dictionary_bytes[index])
        dictionary_hashes.add(rolling.value)
        for index in range(window_size, len(dictionary_bytes)):
            dictionary_hashes.add(rolling.slide(dictionary_bytes[index - window_size], dictionary_bytes[index]))
        rolling.reset()
        for index in range(window_size):
            rolling.append(content_bytes[index])
        matched_windows = 1 if rolling.value in dictionary_hashes else 0
        total_windows = 1
        for index in range(window_size, len(content_bytes)):
            if (
                rolling.slide(
                    content_bytes[index - window_size],
                    content_bytes[index],
                )
                in dictionary_hashes
            ):
                matched_windows += 1
            total_windows += 1
        return matched_windows / total_windows

    @staticmethod
    def _parse_match(header: str) -> str | None:
        marker = 'match="'
        start = header.find(marker)
        if start < 0:
            return None
        value_start = start + len(marker)
        end = header.find('"', value_start)
        if end < 0:
            return None
        return header[value_start:end]
