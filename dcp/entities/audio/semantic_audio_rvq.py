"""Semantic-first multi-scale audio RVQ frame coding."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.entities.audio._bit_fields import read_unsigned_field, write_unsigned_field
from dcp.entities.audio.factorized_rvq import SKIP, FactorizedRvq
from dcp.entities.bit import ProgressiveHint
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream

_DIMENSION_BITS = 16
_TOKEN_BITS = 16
_COUNT_BITS = 8
_MAXIMUM_DIMENSION = (1 << _DIMENSION_BITS) - 1
_MAXIMUM_COUNT = (1 << _COUNT_BITS) - 1
SKIP_TOKEN = _MAXIMUM_DIMENSION
_MAXIMUM_INDEX = SKIP_TOKEN - 1


class _Unset:
    __slots__ = ()


_UNSET = _Unset()
_HintArgument = ProgressiveHint | None | _Unset


class Frame:
    """Immutable semantic token plus per-scale RVQ token lists."""

    def __init__(
        self,
        dimension: int,
        semantic_index: int,
        scale_indices: Sequence[Sequence[int]],
    ) -> None:
        if dimension <= 0 or dimension > _MAXIMUM_DIMENSION:
            raise InvalidArgumentError(f"Dimension must be in range 1-{_MAXIMUM_DIMENSION}.")
        if semantic_index < 0 or semantic_index > _MAXIMUM_INDEX:
            raise InvalidArgumentError("Semantic index is out of range.")
        if scale_indices is None or len(scale_indices) > _MAXIMUM_COUNT:
            raise InvalidArgumentError("Scale token list is invalid.")
        copied: list[tuple[int, ...]] = []
        for stage_indices in scale_indices:
            if stage_indices is None or len(stage_indices) > _MAXIMUM_COUNT:
                raise InvalidArgumentError("Scale stage token list is invalid.")
            stage = tuple(int(token) for token in stage_indices)
            for token in stage:
                if token != SKIP and (token < 0 or token > _MAXIMUM_INDEX):
                    raise InvalidArgumentError("Scale token is out of range.")
            copied.append(stage)
        self._dimension = dimension
        self._semantic_index = semantic_index
        self._scale_indices = tuple(copied)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def semantic_index(self) -> int:
        return self._semantic_index

    @property
    def scale_indices(self) -> tuple[tuple[int, ...], ...]:
        return self._scale_indices

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Frame):
            return NotImplemented
        return (
            self._dimension == other._dimension
            and self._semantic_index == other._semantic_index
            and self._scale_indices == other._scale_indices
        )

    def __repr__(self) -> str:
        return (
            f"Frame(dimension={self._dimension!r}, semantic_index={self._semantic_index!r}, "
            f"scale_indices={self._scale_indices!r})"
        )


def _resolve_hint(hint: _HintArgument) -> ProgressiveHint | None:
    if isinstance(hint, _Unset):
        return None
    if hint is None:
        raise InvalidArgumentError("Progressive hint must not be null.")
    return hint


def _allowed_scale_count(scale_count: int, hint: ProgressiveHint) -> int:
    allowed = 0
    for scale in range(scale_count):
        if hint.allows_quality_layer(scale + 1):
            allowed += 1
        else:
            break
    return allowed


def _validate_entry(dimension: int, entry: Sequence[float]) -> None:
    if entry is None or len(entry) != dimension:
        raise InvalidArgumentError("Codebook entry dimension mismatch.")
    for value in entry:
        if not math.isfinite(value):
            raise InvalidArgumentError("Codebook values must be finite.")


def _validate_semantic_codebook(dimension: int, semantic_codebook: Sequence[Sequence[float]]) -> None:
    if semantic_codebook is None or len(semantic_codebook) == 0:
        raise InvalidArgumentError("Semantic codebook must not be null or empty.")
    for entry in semantic_codebook:
        _validate_entry(dimension, entry)


def _validate_scale_codebooks(
    dimension: int,
    scale_codebooks: Sequence[Sequence[Sequence[Sequence[float]]]],
) -> None:
    if scale_codebooks is None:
        raise InvalidArgumentError("Scale codebooks must not be null.")
    for stages in scale_codebooks:
        if stages is None or len(stages) == 0:
            raise InvalidArgumentError("Scale stage list must not be null or empty.")
        for stage in stages:
            if stage is None or len(stage) == 0:
                raise InvalidArgumentError("Scale codebook stage must not be null or empty.")
            for entry in stage:
                _validate_entry(dimension, entry)


def _validate_vector(vector: Sequence[float]) -> None:
    if vector is None or len(vector) == 0:
        raise InvalidArgumentError("Vector must not be null or empty.")
    for value in vector:
        if not math.isfinite(value):
            raise InvalidArgumentError("Vector values must be finite.")


def _validate_frame_and_codebooks(
    frame: Frame,
    semantic_codebook: Sequence[Sequence[float]],
    scale_codebooks: Sequence[Sequence[Sequence[Sequence[float]]]],
) -> None:
    if frame is None:
        raise InvalidArgumentError("Frame must not be null.")
    _validate_semantic_codebook(frame.dimension, semantic_codebook)
    _validate_scale_codebooks(frame.dimension, scale_codebooks)
    scale_indices = frame.scale_indices
    if len(scale_indices) > len(scale_codebooks):
        raise InvalidArgumentError("Frame scale count exceeds available codebooks.")
    if frame.semantic_index >= len(semantic_codebook):
        raise InvalidArgumentError("Semantic token is outside its codebook.")
    for scale in range(len(scale_indices)):
        if len(scale_indices[scale]) != len(scale_codebooks[scale]):
            raise InvalidArgumentError("Frame scale stage count does not match codebooks.")


def _nearest_semantic(vector: Sequence[float], codebook: Sequence[Sequence[float]]) -> int:
    best = -1
    best_distance = math.inf
    for entry in range(len(codebook)):
        distance = 0.0
        for axis in range(len(vector)):
            difference = float(vector[axis]) - float(codebook[entry][axis])
            distance += difference * difference
        if distance < best_distance:
            best_distance = distance
            best = entry
    return best


class SemanticAudioRvq:
    """Semantic token followed by progressive factorized RVQ refinement scales."""

    SKIP_TOKEN = SKIP_TOKEN

    @staticmethod
    def quantize_frame(
        vector: Sequence[float],
        semantic_codebook: Sequence[Sequence[float]],
        scale_codebooks: Sequence[Sequence[Sequence[Sequence[float]]]],
    ) -> Frame:
        _validate_vector(vector)
        dimension = len(vector)
        _validate_semantic_codebook(dimension, semantic_codebook)
        _validate_scale_codebooks(dimension, scale_codebooks)
        semantic_index = _nearest_semantic(vector, semantic_codebook)
        residual = [float(value) for value in vector]
        semantic = semantic_codebook[semantic_index]
        for axis in range(dimension):
            residual[axis] -= semantic[axis]
        scale_indices: list[tuple[int, ...]] = []
        for scale in range(len(scale_codebooks)):
            result = FactorizedRvq.quantize(residual, scale_codebooks[scale])
            scale_indices.append(result.indices)
            reconstruction = result.reconstruction
            for axis in range(dimension):
                residual[axis] -= reconstruction[axis]
        return Frame(dimension, semantic_index, scale_indices)

    @staticmethod
    def reconstruct(
        frame: Frame,
        semantic_codebook: Sequence[Sequence[float]],
        scale_codebooks: Sequence[Sequence[Sequence[Sequence[float]]]],
        hint: _HintArgument = _UNSET,
    ) -> tuple[float, ...]:
        prefixes = SemanticAudioRvq.progressive_reconstruction(frame, semantic_codebook, scale_codebooks, hint)
        return prefixes[-1]

    @staticmethod
    def progressive_reconstruction(
        frame: Frame,
        semantic_codebook: Sequence[Sequence[float]],
        scale_codebooks: Sequence[Sequence[Sequence[Sequence[float]]]],
        hint: _HintArgument = _UNSET,
    ) -> tuple[tuple[float, ...], ...]:
        resolved_hint = _resolve_hint(hint)
        _validate_frame_and_codebooks(frame, semantic_codebook, scale_codebooks)
        if resolved_hint is None:
            scale_limit = len(frame.scale_indices)
        else:
            scale_limit = _allowed_scale_count(len(frame.scale_indices), resolved_hint)
        return SemanticAudioRvq._progressive_reconstruction_up_to(
            frame, semantic_codebook, scale_codebooks, scale_limit
        )

    @staticmethod
    def _progressive_reconstruction_up_to(
        frame: Frame,
        semantic_codebook: Sequence[Sequence[float]],
        scale_codebooks: Sequence[Sequence[Sequence[Sequence[float]]]],
        scale_limit: int,
    ) -> tuple[tuple[float, ...], ...]:
        scale_indices = frame.scale_indices
        prefixes: list[tuple[float, ...]] = [tuple(float(value) for value in semantic_codebook[frame.semantic_index])]
        for scale in range(scale_limit):
            decoded = FactorizedRvq.reconstruct(scale_indices[scale], scale_codebooks[scale])
            cumulative = list(prefixes[scale])
            for axis in range(len(cumulative)):
                cumulative[axis] += decoded[axis]
            prefixes.append(tuple(cumulative))
        return tuple(prefixes)

    @staticmethod
    def write_frame(
        output: BitOutputStream,
        frame: Frame,
        hint: _HintArgument = _UNSET,
    ) -> None:
        resolved_hint = _resolve_hint(hint)
        if resolved_hint is None:
            if frame is None:
                raise InvalidArgumentError("Frame must not be null.")
            scale_limit = len(frame.scale_indices)
        else:
            if frame is None:
                raise InvalidArgumentError("Frame must not be null.")
            scale_limit = _allowed_scale_count(len(frame.scale_indices), resolved_hint)
        SemanticAudioRvq._write_frame_up_to(output, frame, scale_limit)

    @staticmethod
    def _write_frame_up_to(output: BitOutputStream, frame: Frame, scale_limit: int) -> None:
        if output is None:
            raise InvalidArgumentError("Output must not be null.")
        scale_indices = frame.scale_indices
        write_unsigned_field(output, frame.dimension, _DIMENSION_BITS)
        write_unsigned_field(output, frame.semantic_index, _TOKEN_BITS)
        write_unsigned_field(output, scale_limit, _COUNT_BITS)
        for scale in range(scale_limit):
            stage_indices = scale_indices[scale]
            write_unsigned_field(output, len(stage_indices), _COUNT_BITS)
            for token in stage_indices:
                write_unsigned_field(output, SKIP_TOKEN if token == SKIP else token, _TOKEN_BITS)

    @staticmethod
    def read_frame(
        input_stream: BitInputStream,
        hint: _HintArgument = _UNSET,
    ) -> Frame:
        if input_stream is None:
            raise InvalidArgumentError("Input must not be null.")
        resolved_hint = _resolve_hint(hint)
        return SemanticAudioRvq._read_frame_up_to(input_stream, resolved_hint)

    @staticmethod
    def _read_frame_up_to(input_stream: BitInputStream, hint: ProgressiveHint | None) -> Frame:
        dimension = read_unsigned_field(input_stream, _DIMENSION_BITS)
        semantic_index = read_unsigned_field(input_stream, _TOKEN_BITS)
        scale_count = read_unsigned_field(input_stream, _COUNT_BITS)
        if hint is None:
            scale_limit = scale_count
        else:
            scale_limit = _allowed_scale_count(scale_count, hint)
        scale_indices: list[list[int]] = []
        for _ in range(scale_limit):
            stage_count = read_unsigned_field(input_stream, _COUNT_BITS)
            stage_indices: list[int] = []
            for _ in range(stage_count):
                token = read_unsigned_field(input_stream, _TOKEN_BITS)
                if token == SKIP_TOKEN:
                    stage_indices.append(SKIP)
                elif token > _MAXIMUM_INDEX:
                    raise InvalidArgumentError("Encoded RVQ token is out of range.")
                else:
                    stage_indices.append(token)
            scale_indices.append(stage_indices)
        return Frame(dimension, semantic_index, scale_indices)


SemanticAudioRvq.Frame = Frame  # type: ignore[attr-defined]
