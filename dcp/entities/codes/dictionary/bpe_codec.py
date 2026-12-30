"""Byte-level Byte Pair Encoding (BPE) codec."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport, BufferingBitStreamCodec
from dcp.entities.constants import BITS_IN_A_BYTE, BITS_IN_A_SHORT
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_BASE_TOKEN_COUNT = 256
_SMALL_TOKEN_BITS = BITS_IN_A_BYTE
_LARGE_TOKEN_BITS = BITS_IN_A_SHORT
_SMALL_TOKEN_CAPACITY = 1 << _SMALL_TOKEN_BITS
_TUNED_MAXIMUM_MERGES = 256
_MAXIMUM_MERGES = _TUNED_MAXIMUM_MERGES
_MAXIMUM_EXPANSION_BYTES = 4 * 1024 * 1024
_INT_MAX = (1 << 31) - 1


class BpeCodec(BitStreamCodec[int | None], BufferingBitStreamCodec):
    """Iteratively merge frequent adjacent byte pairs into a serialized token stream."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "BPE")
        if length == 0:
            BitStreamCodecSupport.write_unsigned(output, 0, 32)
            return
        data = BitStreamCodecSupport.read_bytes(input, length)
        sequence = list(data)
        merges: list[tuple[int, int]] = []
        while len(merges) < _MAXIMUM_MERGES:
            pair_counts: dict[int, int] = {}
            best_pair_key = -1
            best_count = 0
            for index in range(len(sequence) - 1):
                pair_key = (sequence[index] << 32) | sequence[index + 1]
                count = pair_counts.get(pair_key, 0) + 1
                pair_counts[pair_key] = count
                if count > best_count or (count == best_count and (best_pair_key == -1 or pair_key < best_pair_key)):
                    best_count = count
                    best_pair_key = pair_key
            if best_count < 2:
                break
            left = best_pair_key >> 32
            right = best_pair_key & 0xFFFFFFFF
            new_token = _BASE_TOKEN_COUNT + len(merges)
            merges.append((left, right))
            next_sequence: list[int] = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                    next_sequence.append(new_token)
                    index += 2
                else:
                    next_sequence.append(sequence[index])
                    index += 1
            sequence = next_sequence
        BitStreamCodecSupport.write_unsigned(output, len(sequence), 32)
        token_bits = _LARGE_TOKEN_BITS if _BASE_TOKEN_COUNT + len(merges) > _SMALL_TOKEN_CAPACITY else _SMALL_TOKEN_BITS
        BitStreamCodecSupport.write_unsigned(output, token_bits, BITS_IN_A_BYTE)
        BitStreamCodecSupport.write_unsigned(output, len(merges), BITS_IN_A_SHORT)
        for left, right in merges:
            BitStreamCodecSupport.write_unsigned(output, left, BITS_IN_A_SHORT)
            BitStreamCodecSupport.write_unsigned(output, right, BITS_IN_A_SHORT)
        for token in sequence:
            BitStreamCodecSupport.write_unsigned(output, token, token_bits)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        token_count = BitStreamCodecSupport.read_unsigned(input, 32)
        if token_count < 0 or token_count > _INT_MAX:
            raise InvalidArgumentError(f"Encoded token count out of range. Count: {token_count}")
        if token_count == 0:
            return
        token_bits = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_BYTE)
        if token_bits != _SMALL_TOKEN_BITS and token_bits != _LARGE_TOKEN_BITS:
            raise InvalidArgumentError(f"Unsupported token width: {token_bits}")
        merge_count = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_SHORT)
        merges: list[tuple[int, int]] = []
        for _ in range(merge_count):
            left = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_SHORT)
            right = BitStreamCodecSupport.read_unsigned(input, BITS_IN_A_SHORT)
            merges.append((left, right))
        total_tokens = _BASE_TOKEN_COUNT + merge_count
        expansions: list[bytes | None] = [bytes([symbol]) for symbol in range(_BASE_TOKEN_COUNT)]
        expansions.extend([None] * merge_count)
        for merge_iter, (left_token, right_token) in enumerate(merges):
            new_token = _BASE_TOKEN_COUNT + merge_iter
            if left_token < 0 or left_token >= new_token or right_token < 0 or right_token >= new_token:
                raise InvalidArgumentError("BPE merge references invalid token.")
            left_expansion = expansions[left_token]
            right_expansion = expansions[right_token]
            if left_expansion is None or right_expansion is None:
                raise InvalidArgumentError("BPE merge references invalid token.")
            combined = left_expansion + right_expansion
            if len(combined) > _MAXIMUM_EXPANSION_BYTES:
                raise InvalidArgumentError("BPE expansion too large.")
            expansions[new_token] = combined
        expanded_size = 0
        for _ in range(token_count):
            token = BitStreamCodecSupport.read_unsigned(input, token_bits)
            if token < 0 or token >= total_tokens:
                raise InvalidArgumentError(f"Token out of range. Token: {token}")
            expansion = expansions[token]
            if expansion is None:
                raise InvalidArgumentError("Token has no BPE expansion.")
            expanded_size += len(expansion)
            if expanded_size > _INT_MAX - 8:
                raise InvalidArgumentError("BPE decoded output too large.")
            output.write_bytes(expansion)
