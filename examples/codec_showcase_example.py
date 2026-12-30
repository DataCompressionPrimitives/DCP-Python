"""Runs several core codecs over the same realistic payload to compare usability and ratios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from dcp.entities.bit import BitStreamCodec
from dcp.entities.codes import (
    AcbCodec,
    AdaptiveHuffmanCodec,
    AnsCodec,
    BpeCodec,
    BrotliCodec,
    CanonicalHuffmanCodec,
    CtwCodec,
    HuffmanCodec,
    InterleavedAnsCodec,
    LzCodec,
    LzwCodec,
    PpmCodec,
    RangeCodec,
    SnappyCodec,
    TunstallCodec,
    ZstandardCodec,
)
from examples.example_streams import decode, encode

_SENTENCE = "Data compression primitives: streaming codecs, symbols and math. "


@dataclass(frozen=True)
class ShowcaseRow:
    """Compression result for one codec on the showcase payload."""

    name: str
    input_bytes: int
    encoded_bytes: int
    round_trip: bool


def sample_payload() -> bytes:
    """Return the repeated text payload shared by every showcase codec."""

    return (_SENTENCE * 120).encode("utf-8")


def codecs() -> list[BitStreamCodec[Optional[int]]]:
    """Return fresh instances of the core byte codecs."""

    return [
        HuffmanCodec(),
        CanonicalHuffmanCodec(),
        RangeCodec(),
        LzCodec(),
        LzwCodec(),
        BrotliCodec(),
        SnappyCodec(),
        ZstandardCodec(),
    ]


def extended_codecs() -> list[BitStreamCodec[Optional[int]]]:
    """Return fresh instances of the extended statistical codecs."""

    return [
        TunstallCodec(),
        PpmCodec(),
        AcbCodec(),
        CtwCodec(),
        BpeCodec(),
        AnsCodec(),
        AdaptiveHuffmanCodec(),
        InterleavedAnsCodec(),
    ]


def run() -> list[ShowcaseRow]:
    """Encode and decode the showcase payload with every core codec."""

    input_bytes = sample_payload()
    rows: list[ShowcaseRow] = []
    for codec in codecs():
        encoded = encode(codec, input_bytes)
        decoded = decode(codec, encoded, len(input_bytes))
        rows.append(
            ShowcaseRow(
                name=type(codec).__name__,
                input_bytes=len(input_bytes),
                encoded_bytes=len(encoded),
                round_trip=decoded == input_bytes,
            )
        )
    return rows


__all__ = ["ShowcaseRow", "codecs", "extended_codecs", "run", "sample_payload"]
