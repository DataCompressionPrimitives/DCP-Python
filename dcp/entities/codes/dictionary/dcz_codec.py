"""RFC 9842 dcz Dictionary-Compressed Zstandard framing codec."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BufferingBitStreamCodec
from dcp.entities.codes.dictionary.dictionary_codec_support import DictionaryCodecSupport
from dcp.entities.codes.dictionary.shared_dictionary_hint import SharedDictionaryHint
from dcp.entities.codes.dictionary.zstandard_codec import ZstandardCodec
from dcp.io import BitInputStream, BitOutputStream

_MAGIC = b"\x5e\x2a\x4d\x18\x20\x00\x00\x00"


class DczCodec(BitStreamCodec[SharedDictionaryHint | None], BufferingBitStreamCodec):
    """Frame dictionary-prefixed content with the dcz magic and digest."""

    def encode_to(
        self,
        output: BitOutputStream,
        input: BitInputStream,
        hint: SharedDictionaryHint | None,
    ) -> None:
        DictionaryCodecSupport.encode(output, input, hint, ZstandardCodec(), _MAGIC)

    def decode_from(
        self,
        input: BitInputStream,
        output: BitOutputStream,
        hint: SharedDictionaryHint | None,
    ) -> None:
        DictionaryCodecSupport.decode(input, output, hint, ZstandardCodec(), _MAGIC)
