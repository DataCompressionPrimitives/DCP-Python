"""Real-world 3D Gaussian-splat LOD showcase built from the Utah teapot mesh."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.graphics import GaussianSplatLod, SplatAttributeAtlas
from dcp.entities.graphics.gaussian_splat_lod import Splat
from examples.graphics.teapot_obj import TeapotObj


@dataclass(frozen=True)
class Result:
    """Summary of teapot splat clustering and wavelet attribute atlas round-trip."""

    splat_count: int
    cluster_count: int
    atlas_width: int
    atlas_height: int
    residuals_exact: bool
    wavelet_error: float


def _to_float32(value: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", value))[0])


def load_splats(vertices: Sequence[Sequence[float]]) -> list[Splat]:
    """Create one synthetic Gaussian splat per teapot vertex."""

    scale = (_to_float32(0.05), _to_float32(0.05), _to_float32(0.05))
    opacity = _to_float32(0.8)
    splats: list[Splat] = []
    for vertex in vertices:
        position = (
            _to_float32(float(vertex[0])),
            _to_float32(float(vertex[1])),
            _to_float32(float(vertex[2])),
        )
        splats.append(Splat(position, scale, 0, opacity, position))
    return splats


def run() -> Result:
    """Run the teapot splat LOD clustering and wavelet atlas demo."""

    vertices = TeapotObj.load().vertices
    splats = load_splats(vertices)
    clusters = GaussianSplatLod.build_clusters(splats, 32)
    exact = True
    for cluster in clusters:
        reconstructed = cluster.reconstruct_child_positions()
        children = cluster.children
        index = 0
        while exact and index < len(children):
            expected = children[index].position
            for axis in range(3):
                if abs(expected[axis] - reconstructed[index][axis]) > 1.0e-5:
                    exact = False
                    break
            index += 1
    atlas = SplatAttributeAtlas.from_splats(splats)
    inverse = atlas.wavelet_forward().wavelet_inverse()
    max_error = 0.0
    for channel in range(atlas.channels):
        original = atlas.plane(channel)
        restored = inverse.plane(channel)
        for index in range(len(original)):
            max_error = max(max_error, abs(original[index] - restored[index]))
    return Result(
        splat_count=len(splats),
        cluster_count=len(clusters),
        atlas_width=atlas.width,
        atlas_height=atlas.height,
        residuals_exact=exact,
        wavelet_error=max_error,
    )


__all__ = ["Result", "load_splats", "run"]
