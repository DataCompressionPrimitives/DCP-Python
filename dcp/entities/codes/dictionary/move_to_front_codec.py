"""Move-to-front transform codec for byte streams."""

from __future__ import annotations

from dcp.entities.bit import BitStreamCodec, BitStreamCodecSupport
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class MoveToFrontCodec(BitStreamCodec[int | None]):
    """Replace each byte with its index in a 256-entry move-to-front table."""

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "MTF")
        symbols = list(range(256))
        for _ in range(length):
            symbol = BitStreamCodecSupport.read_unsigned(input, 8)
            position = self._find_position(symbols, symbol)
            BitStreamCodecSupport.write_unsigned(output, position, 8)
            self._move_to_front(symbols, position)

    def decode_from(self, input: BitInputStream, output: BitOutputStream, hint: int | None) -> None:
        length = BitStreamCodecSupport.checked_int_length(hint, "MTF")
        symbols = list(range(256))
        for _ in range(length):
            position = BitStreamCodecSupport.read_unsigned(input, 8)
            symbol = symbols[position]
            BitStreamCodecSupport.write_unsigned(output, symbol, 8)
            self._move_to_front(symbols, position)

    @staticmethod
    def _find_position(symbols: list[int], symbol: int) -> int:
        for index, value in enumerate(symbols):
            if value == symbol:
                return index
        raise InvalidArgumentError(f"Symbol not found in table. Symbol: {symbol}")

    @staticmethod
    def _move_to_front(symbols: list[int], position: int) -> None:
        symbol = symbols[position]
        for index in range(position, 0, -1):
            symbols[index] = symbols[index - 1]
        symbols[0] = symbol
