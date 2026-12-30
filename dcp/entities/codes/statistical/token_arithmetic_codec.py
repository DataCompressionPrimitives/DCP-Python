"""Arithmetic token coder with caller-supplied probability distributions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple, runtime_checkable

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.entities.entropy import ArithmeticCodingEngine
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream, BytesLike
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

_SCALE_BITS = 12
_TOTAL = 1 << _SCALE_BITS


@runtime_checkable
class TokenDistribution(Protocol):
    """Caller-supplied token probability model."""

    def probability(self, position: int, token: int) -> float:
        """Return the unnormalized probability of ``token`` at ``position``."""


@dataclass(frozen=True)
class TokenArithmeticHint:
    """Immutable token coding hint."""

    token_count: int
    alphabet_size: int
    distribution: TokenDistribution

    def __post_init__(self) -> None:
        if self.token_count < 0:
            raise InvalidArgumentError(f"Token count must be non-negative: {self.token_count}")
        if self.alphabet_size < 1 or self.alphabet_size > 256:
            raise InvalidArgumentError(f"Alphabet size must be in range 1-256: {self.alphabet_size}")
        if self.distribution is None:
            raise InvalidArgumentError("Token distribution must not be null.")


Hint = TokenArithmeticHint
_TokenDistribution = TokenDistribution


class TokenArithmeticCodec(BitStreamCodec[TokenArithmeticHint]):
    """Arithmetic coder using per-position token probability distributions."""

    Hint = TokenArithmeticHint
    TokenDistribution = _TokenDistribution

    def encode_to(self, output: BitOutputStream, input_stream: BitInputStream, hint: TokenArithmeticHint) -> None:
        _validate_streams(output, input_stream, hint)
        if hint.token_count == 0:
            return
        encoder = ArithmeticCodingEngine.Encoder(output)
        for position in range(hint.token_count):
            token = input_stream.read_byte() & 0xFF
            if token >= hint.alphabet_size:
                raise InvalidArgumentError(f"Token {token} exceeds alphabet size {hint.alphabet_size}")
            cumulative, frequencies = _build_table(hint, position)
            if frequencies[token] == 0:
                raise InvalidArgumentError(f"Token {token} has zero probability at position {position}")
            encoder.encode(cumulative[token], cumulative[token] + frequencies[token], _TOTAL)
        encoder.finish()
        BitStreamCodecSupport.write_unsigned(output, 0, 32)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: TokenArithmeticHint) -> None:
        _validate_streams(output, input_stream, hint)
        if hint.token_count == 0:
            return
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        for position in range(hint.token_count):
            cumulative, frequencies = _build_table(hint, position)
            value = decoder.value(_TOTAL)
            token = 0
            while token < hint.alphabet_size - 1 and value >= cumulative[token] + frequencies[token]:
                token += 1
            if frequencies[token] == 0:
                raise InvalidArgumentError("Token arithmetic table has no symbol for value.")
            decoder.update(cumulative[token], cumulative[token] + frequencies[token], _TOTAL)
            output.write_byte(token)

    def encode(self, tokens: BytesLike, hint: TokenArithmeticHint) -> bytes:
        """Convenience helper encoding tokens into bytes."""

        output = ByteArrayBitOutputStream()
        self.encode_to(output, ByteArrayBitInputStream(bytes(tokens)), hint)
        return output.to_bytes()

    def decode(self, data: BytesLike, hint: TokenArithmeticHint) -> bytes:
        """Convenience helper decoding bytes into tokens."""

        output = ByteArrayBitOutputStream()
        self.decode_from(ByteArrayBitInputStream(bytes(data)), output, hint)
        return output.to_bytes()


def _validate_streams(
    output: Optional[BitOutputStream],
    input_stream: Optional[BitInputStream],
    hint: Optional[TokenArithmeticHint],
) -> None:
    if output is None or input_stream is None:
        raise InvalidArgumentError("Output and input streams must not be null.")
    if hint is None:
        raise InvalidArgumentError("Token arithmetic hint must not be null.")


def _build_table(hint: TokenArithmeticHint, position: int) -> Tuple[List[int], List[int]]:
    alphabet_size = hint.alphabet_size
    probabilities = [0.0] * alphabet_size
    total_probability = 0.0
    for token in range(alphabet_size):
        probability = hint.distribution.probability(position, token)
        if not math.isfinite(probability) or probability < 0.0:
            raise InvalidArgumentError(f"Invalid token probability at position {position} token {token}: {probability}")
        probabilities[token] = probability
        total_probability += probability
    if not (total_probability > 0.0):
        raise InvalidArgumentError("Token distribution has zero total mass.")
    frequencies = [0] * alphabet_size
    total = 0
    for token in range(alphabet_size):
        if probabilities[token] > 0.0:
            scaled = probabilities[token] / total_probability * _TOTAL
            frequencies[token] = max(1, math.floor(scaled + 0.5))
            total += frequencies[token]
    while total > _TOTAL:
        largest = 0
        for token in range(1, alphabet_size):
            if frequencies[token] > frequencies[largest]:
                largest = token
        if frequencies[largest] <= 1:
            raise InvalidArgumentError("Unable to normalize token distribution.")
        frequencies[largest] -= 1
        total -= 1
    while total < _TOTAL:
        largest = 0
        for token in range(1, alphabet_size):
            if frequencies[token] > frequencies[largest]:
                largest = token
        if frequencies[largest] == 0:
            frequencies[largest] = 1
        else:
            frequencies[largest] += 1
        total += 1
    cumulative = [0] * alphabet_size
    running = 0
    for token in range(alphabet_size):
        cumulative[token] = running
        running += frequencies[token]
    return cumulative, frequencies


__all__ = [
    "Hint",
    "TokenArithmeticCodec",
    "TokenArithmeticHint",
    "TokenDistribution",
]
