"""Real-world Utah teapot OBJ compression showcase."""

from __future__ import annotations

import math
from dataclasses import dataclass

from dcp.entities.codes import FrameOfReference
from dcp.entities.graphics import Morton3D
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.graphics.teapot_obj import TeapotObj

SCALE = 1_000_000.0


@dataclass(frozen=True)
class Statistics:
    """Summary of Morton-sorted frame-of-reference teapot vertex coding."""

    vertex_count: int
    face_count: int
    raw_bytes: int
    compressed_bytes: int
    round_trip: bool


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


def _quantize(value: float, minimum: float, maximum: float) -> int:
    span = maximum - minimum
    if span == 0.0:
        return 0
    maximum_coordinate = (1 << Morton3D.BITS_PER_COORDINATE) - 1
    rounded = _java_round((value - minimum) / span * maximum_coordinate)
    return max(0, min(maximum_coordinate, rounded))


def run() -> Statistics:
    """Run the Morton-ordered teapot vertex column compression demo."""

    mesh = TeapotObj.load()
    vertices = mesh.vertices
    face_count = mesh.face_count
    count = len(vertices)
    minimum = [math.inf, math.inf, math.inf]
    maximum = [-math.inf, -math.inf, -math.inf]
    for vertex in vertices:
        for axis in range(3):
            minimum[axis] = min(minimum[axis], vertex[axis])
            maximum[axis] = max(maximum[axis], vertex[axis])
    mx: list[int] = []
    my: list[int] = []
    mz: list[int] = []
    for vertex in vertices:
        mx.append(_quantize(vertex[0], minimum[0], maximum[0]))
        my.append(_quantize(vertex[1], minimum[1], maximum[1]))
        mz.append(_quantize(vertex[2], minimum[2], maximum[2]))
    order = Morton3D.sort_order(mx, my, mz)
    xs: list[int] = []
    ys: list[int] = []
    zs: list[int] = []
    for vertex_index in order:
        vertex = vertices[vertex_index]
        xs.append(_java_round(vertex[0] * SCALE))
        ys.append(_java_round(vertex[1] * SCALE))
        zs.append(_java_round(vertex[2] * SCALE))
    output = ByteArrayBitOutputStream()
    FrameOfReference.write_ints(output, xs, 256)
    FrameOfReference.write_ints(output, ys, 256)
    FrameOfReference.write_ints(output, zs, 256)
    encoded = output.to_bytes()
    input_stream = ByteArrayBitInputStream(encoded)
    restored_x = FrameOfReference.read_ints(input_stream)
    restored_y = FrameOfReference.read_ints(input_stream)
    restored_z = FrameOfReference.read_ints(input_stream)
    round_trip = xs == restored_x and ys == restored_y and zs == restored_z
    raw_bytes = count * 3 * 4
    return Statistics(
        vertex_count=count,
        face_count=face_count,
        raw_bytes=raw_bytes,
        compressed_bytes=len(encoded),
        round_trip=round_trip,
    )


__all__ = ["SCALE", "Statistics", "run"]
