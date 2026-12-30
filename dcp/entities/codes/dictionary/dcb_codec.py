"""RFC 9842 dcb Dictionary-Compressed Brotli framing codec."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BufferingBitStreamCodec
from dcp.entities.codes.dictionary.brotli_codec import BrotliCodec
from dcp.entities.codes.dictionary.dictionary_codec_support import DictionaryCodecSupport
from dcp.entities.codes.dictionary.shared_dictionary_hint import SharedDictionaryHint
from dcp.io import BitInputStream, BitOutputStream

_MAGIC = b"\xffDCB"


class DcbCodec(BitStreamCodec[SharedDictionaryHint | None], BufferingBitStreamCodec):
    """Frame dictionary-prefixed content with the dcb magic and digest."""

    def encode_to(
        self,
        output: BitOutputStream,
        input: BitInputStream,
        hint: SharedDictionaryHint | None,
    ) -> None:
        DictionaryCodecSupport.encode(output, input, hint, BrotliCodec(), _MAGIC)

    def decode_from(
        self,
        input: BitInputStream,
        output: BitOutputStream,
        hint: SharedDictionaryHint | None,
    ) -> None:
        DictionaryCodecSupport.decode(input, output, hint, BrotliCodec(), _MAGIC)
