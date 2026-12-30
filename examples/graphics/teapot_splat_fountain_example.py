"""Progressive Gaussian-splat LOD streaming with fountain symbols."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.graphics import GaussianSplatLod
from dcp.entities.graphics.gaussian_splat_lod import Cluster
from dcp.entities.radio import XorFountainCodec
from dcp.entities.radio.xor_fountain_codec import Decoder
from dcp.errors import InvalidStateError
from examples.graphics.teapot_obj import TeapotObj
from examples.graphics.teapot_splat_lod_example import load_splats

CLUSTER_SIZE = 512
RESIDUAL_HEADER_BYTES = 4
SPATIAL_COMPONENTS = 3
RESIDUAL_SYMBOL_OVERHEAD = 3
SYMBOL_SEED = 0x7E4705BEEF


@dataclass(frozen=True)
class PointSet:
    """Evaluated splat point set at one progressive decoding stage."""

    point_count: int
    refined_clusters: int
    max_abs_error: float


@dataclass(frozen=True)
class Result:
    """Summary of progressive fountain-coded teapot splat reconstruction."""

    splat_count: int
    cluster_count: int
    source_block_count: int
    symbol_count: int
    block_size_bytes: int
    after_parents: PointSet
    after_two_residuals: PointSet
    full_recovery: PointSet
    full_round_trip: bool


def _to_float32(value: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", value))[0])


def _serialize_parent(cluster: Cluster, block_size: int) -> bytes:
    parent = cluster.parent
    position = parent.position
    scale = parent.scale
    harmonics = parent.spherical_harmonics
    buffer = bytearray(block_size)
    offset = 0
    for axis in range(SPATIAL_COMPONENTS):
        struct.pack_into(">f", buffer, offset, position[axis])
        offset += 4
    for axis in range(SPATIAL_COMPONENTS):
        struct.pack_into(">f", buffer, offset, scale[axis])
        offset += 4
    struct.pack_into(">i", buffer, offset, parent.packed_rotation)
    offset += 4
    struct.pack_into(">f", buffer, offset, parent.opacity)
    offset += 4
    struct.pack_into(">i", buffer, offset, cluster.child_count)
    offset += 4
    struct.pack_into(">i", buffer, offset, len(harmonics))
    offset += 4
    for harmonic in harmonics:
        struct.pack_into(">f", buffer, offset, harmonic)
        offset += 4
    return bytes(buffer)


def _serialize_residuals(cluster: Cluster, block_size: int) -> bytes:
    parent_position = cluster.parent.position
    children = cluster.children
    buffer = bytearray(block_size)
    struct.pack_into(">i", buffer, 0, len(children))
    offset = 4
    for child in children:
        child_position = child.position
        for axis in range(SPATIAL_COMPONENTS):
            residual = _to_float32(child_position[axis]) - _to_float32(parent_position[axis])
            struct.pack_into(">d", buffer, offset, residual)
            offset += 8
    return bytes(buffer)


def _evaluate(
    blocks: Sequence[bytes | None],
    clusters: Sequence[Cluster],
    cluster_count: int,
) -> PointSet:
    points = 0
    refined = 0
    max_abs_error = 0.0
    for cluster in range(cluster_count):
        parent_block = blocks[cluster]
        if parent_block is None:
            continue
        if len(parent_block) < 36:
            raise InvalidStateError("Truncated parent cluster block.")
        parent_position = [
            float(struct.unpack_from(">f", parent_block, axis * 4)[0]) for axis in range(SPATIAL_COMPONENTS)
        ]
        child_count = int(struct.unpack_from(">i", parent_block, 32)[0])
        residual_block = blocks[cluster_count + cluster]
        if residual_block is None:
            points += 1
            continue
        if len(residual_block) < 4:
            raise InvalidStateError("Residual block does not match parent cluster.")
        residual_count = int(struct.unpack_from(">i", residual_block, 0)[0])
        if (
            residual_count != child_count
            or residual_count != clusters[cluster].child_count
            or residual_count < 0
            or len(residual_block) - 4 < residual_count * SPATIAL_COMPONENTS * 8
        ):
            raise InvalidStateError("Residual block does not match parent cluster.")
        children = clusters[cluster].children
        residual_offset = 4
        for child in range(residual_count):
            expected = children[child].position
            for axis in range(SPATIAL_COMPONENTS):
                residual = float(struct.unpack_from(">d", residual_block, residual_offset)[0])
                residual_offset += 8
                reconstructed = parent_position[axis] + residual
                max_abs_error = max(
                    max_abs_error,
                    abs(float(expected[axis]) - reconstructed),
                )
            points += 1
        refined += 1
    return PointSet(points, refined, max_abs_error)


def run() -> Result:
    """Run the progressive teapot splat fountain streaming demo."""

    splats = load_splats(TeapotObj.load().vertices)
    clusters = GaussianSplatLod.build_clusters(splats, CLUSTER_SIZE)
    cluster_count = len(clusters)
    source_block_count = cluster_count * 2
    block_size = RESIDUAL_HEADER_BYTES + CLUSTER_SIZE * SPATIAL_COMPONENTS * 8
    source = bytearray(source_block_count * block_size)
    for cluster in range(cluster_count):
        parent = _serialize_parent(clusters[cluster], block_size)
        residuals = _serialize_residuals(clusters[cluster], block_size)
        start = cluster * block_size
        source[start : start + block_size] = parent
        residual_start = (cluster_count + cluster) * block_size
        source[residual_start : residual_start + block_size] = residuals
    source_bytes = bytes(source)
    symbol_count = source_block_count * RESIDUAL_SYMBOL_OVERHEAD
    symbols = XorFountainCodec.encode(source_bytes, block_size, symbol_count, SYMBOL_SEED)
    decoder = Decoder(source_block_count, block_size)
    for index in range(cluster_count):
        decoder.add_symbol(symbols[index])
    after_parents = decoder.decode_partial()
    parent_points = _evaluate(after_parents, clusters, cluster_count)
    for index in range(cluster_count, cluster_count + 2):
        decoder.add_symbol(symbols[index])
    after_two_residuals = decoder.decode_partial()
    partial_points = _evaluate(after_two_residuals, clusters, cluster_count)
    for index in range(cluster_count + 2, source_block_count):
        decoder.add_symbol(symbols[index])
    full_blocks = decoder.decode_partial()
    full_points = _evaluate(full_blocks, clusters, cluster_count)
    for index in range(source_block_count, len(symbols)):
        decoder.add_symbol(symbols[index])
    final_blocks = decoder.decode_partial()
    final_points = _evaluate(final_blocks, clusters, cluster_count)
    exact = final_points.point_count == len(splats) and final_points.max_abs_error == 0.0
    for block in range(source_block_count):
        start = block * block_size
        final_block = final_blocks[block]
        exact = exact and final_block is not None and final_block == source_bytes[start : start + block_size]
    return Result(
        splat_count=len(splats),
        cluster_count=cluster_count,
        source_block_count=source_block_count,
        symbol_count=symbol_count,
        block_size_bytes=block_size,
        after_parents=parent_points,
        after_two_residuals=partial_points,
        full_recovery=full_points,
        full_round_trip=exact,
    )


__all__ = ["CLUSTER_SIZE", "PointSet", "Result", "SYMBOL_SEED", "run"]
