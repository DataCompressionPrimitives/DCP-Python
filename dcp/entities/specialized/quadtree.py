"""Generic square quadtree partitioner for image/video block layouts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from dcp.errors import InvalidArgumentError


@dataclass(frozen=True)
class Block:
    """An immutable square quadtree block."""

    x: int
    y: int
    size: int


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def partition(
    width: int,
    height: int,
    minimum_block_size: int,
    maximum_block_size: int,
    split_predicate: Callable[[Block], bool] | None,
) -> list[Block]:
    """Partition an image into quadtree ``Block`` leaves."""

    if width <= 0 or height <= 0 or minimum_block_size < 1 or maximum_block_size < minimum_block_size:
        raise InvalidArgumentError("Invalid quadtree dimensions.")
    if not _is_power_of_two(minimum_block_size) or not _is_power_of_two(maximum_block_size):
        raise InvalidArgumentError("Quadtree block sizes must be powers of two.")
    if (
        width % maximum_block_size != 0
        or height % maximum_block_size != 0
        or maximum_block_size % minimum_block_size != 0
    ):
        raise InvalidArgumentError("Quadtree image dimensions must align to block sizes.")
    if split_predicate is None:
        raise InvalidArgumentError("Split predicate must not be null.")
    blocks: list[Block] = []
    for y in range(0, height, maximum_block_size):
        for x in range(0, width, maximum_block_size):
            _split(Block(x, y, maximum_block_size), minimum_block_size, split_predicate, blocks)
    return blocks


def _split(
    block: Block,
    minimum_block_size: int,
    split_predicate: Callable[[Block], bool],
    blocks: list[Block],
) -> None:
    if block.size > minimum_block_size and split_predicate(block):
        half = block.size // 2
        _split(Block(block.x, block.y, half), minimum_block_size, split_predicate, blocks)
        _split(Block(block.x + half, block.y, half), minimum_block_size, split_predicate, blocks)
        _split(Block(block.x, block.y + half, half), minimum_block_size, split_predicate, blocks)
        _split(
            Block(block.x + half, block.y + half, half),
            minimum_block_size,
            split_predicate,
            blocks,
        )
    else:
        blocks.append(block)


__all__ = ["Block", "partition"]
