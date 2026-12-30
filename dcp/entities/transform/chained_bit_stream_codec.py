"""Composition of transform stages ahead of a terminal codec."""

from __future__ import annotations

from typing import Callable, Generic, Iterable, List, Tuple, TypeVar, Union

from dcp.entities.bit import BitStreamCodec
from dcp.entities.transform.bit_stream_transform import BitStreamTransform
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

H = TypeVar("H")

_PipeAction = Callable[[BitOutputStream, BitInputStream, H], None]


def _pipe(input_stream: BitInputStream, hint: H, action: _PipeAction[H]) -> bytes:
    output = ByteArrayBitOutputStream()
    action(output, input_stream, hint)
    return output.to_bytes()


class ChainedBitStreamCodec(BitStreamCodec[H], Generic[H]):
    """Compose zero or more transform stages before a terminal codec."""

    def __init__(
        self,
        terminal: BitStreamCodec[H] | None,
        stages: Union[Iterable[BitStreamTransform[H]], BitStreamTransform[H], None] = (),
        *more_stages: BitStreamTransform[H],
    ) -> None:
        if terminal is None:
            raise InvalidArgumentError("Terminal codec must not be null.")
        if stages is None:
            raise InvalidArgumentError("Transform stages must not be null.")
        if isinstance(stages, BitStreamTransform):
            raw_stages: List[BitStreamTransform[H]] = [stages, *more_stages]
        else:
            if more_stages:
                raise InvalidArgumentError("Transform stages must not be null.")
            raw_stages = list(stages)
        copy: List[BitStreamTransform[H]] = []
        for stage in raw_stages:
            if stage is None:
                raise InvalidArgumentError("Transform stage must not be null.")
            copy.append(stage)
        self._terminal = terminal
        self._transforms: Tuple[BitStreamTransform[H], ...] = tuple(copy)

    @property
    def stage_count(self) -> int:
        return len(self._transforms)

    @property
    def terminal(self) -> BitStreamCodec[H]:
        return self._terminal

    def __len__(self) -> int:
        return len(self._transforms)

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: H) -> None:
        if output is None or input is None:
            raise InvalidArgumentError("Output and input streams must not be null.")
        if not self._transforms:
            self._terminal.encode_to(output, input, hint)
            return
        current = input
        for stage in self._transforms:
            current = ByteArrayBitInputStream(_pipe(current, hint, stage.forward))
        self._terminal.encode_to(output, current, hint)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: H) -> None:
        if input is None or output is None:
            raise InvalidArgumentError("Input and output streams must not be null.")
        if not self._transforms:
            self._terminal.decode_from(input, output, hint)
            return

        def decode_terminal(target: BitOutputStream, source: BitInputStream, stage_hint: H) -> None:
            self._terminal.decode_from(source, target, stage_hint)

        current = ByteArrayBitInputStream(_pipe(input, hint, decode_terminal))
        for index in range(len(self._transforms) - 1, 0, -1):
            stage = self._transforms[index]
            current = ByteArrayBitInputStream(_pipe(current, hint, stage.inverse))
        self._transforms[0].inverse(output, current, hint)
