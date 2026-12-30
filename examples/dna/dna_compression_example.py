"""Compresses and reconstructs a real TP53 DNA fragment as unique DNA symbols."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.entities.symbol import SymbolSequenceCodec
from dcp.errors import InvalidArgumentError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.dna.dna_symbol import DNASymbol

TP53_FRAGMENT = (
    "CTCAAAAGTCTAGAGCCACCGTCCAGGGAGCAGGTAGCTGCTGGGCTCCGGGGACACTTTGCGTTCGGGC"
    "TGGGAGCGTGCTTTCCACGACGGTGACACGCTTCCCTGGATTGGCAGCCAGACTGCCTTCCGGGTCACTG"
    "CCATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATG"
    "GAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCC"
    "CCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTG"
    "CTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCT"
    "GTCATCTTCTGTCCCTTCCCAGAAAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCT"
    "GGGACAGCCA"
)


@dataclass(frozen=True)
class DnaCompressionSummary:
    """Summary of a TP53 DNA compression round trip."""

    bases: int
    encoded_bytes: int
    round_trip: bool


def strand(dna: str) -> list[DNASymbol]:
    """Convert a DNA string into its sequence of unique base symbols."""

    if dna is None:
        raise InvalidArgumentError("DNA must not be null.")
    return [DNASymbol.from_base(base) for base in dna]


def bases(symbols: list[DNASymbol]) -> str:
    """Convert a sequence of DNA symbols back into a base string."""

    if symbols is None:
        raise InvalidArgumentError("Symbols must not be null.")
    return "".join(symbol.base for symbol in symbols)


def encode(dna: str) -> bytes:
    """Encode a DNA string as a canonical Huffman symbol sequence."""

    if dna is None:
        raise InvalidArgumentError("DNA must not be null.")
    codec: SymbolSequenceCodec[DNASymbol] = SymbolSequenceCodec(DNASymbol.from_key)
    output = ByteArrayBitOutputStream()
    codec.write_to(output, strand(dna))
    return output.to_bytes()


def decode(encoded: bytes) -> str:
    """Decode a canonical Huffman DNA symbol sequence back to bases."""

    if encoded is None:
        raise InvalidArgumentError("Encoded data must not be null.")
    codec: SymbolSequenceCodec[DNASymbol] = SymbolSequenceCodec(DNASymbol.from_key)
    return bases(codec.read_from(ByteArrayBitInputStream(encoded)))


def run() -> DnaCompressionSummary:
    """Run the TP53 DNA compression demo and return its summary."""

    encoded = encode(TP53_FRAGMENT)
    decoded = decode(encoded)
    return DnaCompressionSummary(
        bases=len(TP53_FRAGMENT),
        encoded_bytes=len(encoded),
        round_trip=decoded == TP53_FRAGMENT,
    )


__all__ = [
    "TP53_FRAGMENT",
    "DnaCompressionSummary",
    "bases",
    "decode",
    "encode",
    "run",
    "strand",
]
