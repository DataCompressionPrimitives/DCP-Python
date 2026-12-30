"""Composable graph compression showcase on the real Utah teapot mesh."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dcp.entities.codes import RangeCodec
from dcp.entities.graphics import Morton3D
from dcp.entities.primitives import Base128Varint, UnsignedInteger
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from examples.example_streams import decode as decode_stream
from examples.example_streams import encode as encode_stream
from examples.graphics.teapot_obj import TeapotObj

MAGIC = b"DCPGRAPH"
VERSION = 1
MORTON_BITS = 10
MORTON_MAXIMUM = (1 << MORTON_BITS) - 1
_HEADER_BYTES = len(MAGIC) + 1 + 4 * 4
_MAXIMUM_INT32 = (1 << 31) - 1


@dataclass(frozen=True)
class Result:
    """Summary of Morton-ordered CSR graph compression on the teapot mesh."""

    vertex_count: int
    triangle_count: int
    undirected_edge_count: int
    directed_adjacency_count: int
    raw_bytes: int
    compressed_bytes: int
    round_trip: bool


def _java_round(value: float) -> int:
    return math.floor(value + 0.5)


def _quantize(value: float, minimum: float, maximum: float) -> int:
    if maximum <= minimum:
        return 0
    return _java_round((value - minimum) / (maximum - minimum) * MORTON_MAXIMUM)


def _morton_order(vertices: Sequence[Sequence[float]]) -> list[int]:
    minimum = [math.inf, math.inf, math.inf]
    maximum = [-math.inf, -math.inf, -math.inf]
    for vertex in vertices:
        for axis in range(3):
            minimum[axis] = min(minimum[axis], vertex[axis])
            maximum[axis] = max(maximum[axis], vertex[axis])
    x: list[int] = []
    y: list[int] = []
    z: list[int] = []
    for vertex in vertices:
        x.append(_quantize(vertex[0], minimum[0], maximum[0]))
        y.append(_quantize(vertex[1], minimum[1], maximum[1]))
        z.append(_quantize(vertex[2], minimum[2], maximum[2]))
    return Morton3D.sort_order(x, y, z)


def encode(adjacency: Sequence[Sequence[int] | None] | None, directed_count: int) -> bytes:
    """Encode sorted CSR adjacency rows as a compressed DCP graph stream."""

    if adjacency is None:
        raise InvalidArgumentError("Adjacency must not be null.")
    rows: list[Sequence[int]] = []
    for row in adjacency:
        if row is None:
            raise InvalidArgumentError("Adjacency row must not be null.")
        rows.append(row)
    varints = ByteArrayBitOutputStream()
    for row in rows:
        Base128Varint.write_unsigned(varints, len(row))
    for row in rows:
        previous = -1
        for neighbor in row:
            if neighbor <= previous or neighbor >= len(rows):
                raise InvalidArgumentError("Adjacency rows must be sorted and in range.")
            Base128Varint.write_unsigned(varints, neighbor - previous)
            previous = neighbor
    varint_data = varints.to_bytes()
    compressed = encode_stream(RangeCodec(), varint_data)
    output = ByteArrayBitOutputStream()
    output.write_bytes(MAGIC)
    UnsignedInteger(VERSION, 8).write_to(output)
    UnsignedInteger(len(rows), 32).write_to(output)
    UnsignedInteger(directed_count, 32).write_to(output)
    UnsignedInteger(len(varint_data), 32).write_to(output)
    UnsignedInteger(len(compressed), 32).write_to(output)
    output.write_bytes(compressed)
    return output.to_bytes()


def _read_header_int(input_stream: BitInputStream) -> int:
    value = UnsignedInteger.read_from(input_stream, 32).value
    if value > _MAXIMUM_INT32:
        raise InvalidArgumentError("Invalid graph stream header.")
    return value


def _read_unsigned(input_stream: BitInputStream) -> int:
    try:
        return Base128Varint.read_unsigned(input_stream)
    except InvalidStateError as exception:
        raise InvalidArgumentError("Truncated graph varint stream.") from exception


def decode(encoded: bytes | None) -> list[list[int]]:
    """Decode a compressed DCP graph stream back into sorted adjacency rows."""

    if encoded is None:
        raise InvalidArgumentError("Encoded graph must not be null.")
    if len(encoded) < _HEADER_BYTES:
        raise InvalidArgumentError("Truncated graph stream header.")
    input_stream = ByteArrayBitInputStream(encoded)
    magic = input_stream.read_bytes(len(MAGIC))
    if magic != MAGIC:
        raise InvalidArgumentError("Invalid graph stream magic.")
    version = UnsignedInteger.read_from(input_stream, 8).value
    if version != VERSION:
        raise InvalidArgumentError(f"Unsupported graph stream version: {version}")
    vertex_count = _read_header_int(input_stream)
    directed_count = _read_header_int(input_stream)
    varint_length = _read_header_int(input_stream)
    compressed_length = _read_header_int(input_stream)
    if compressed_length > len(encoded) - _HEADER_BYTES:
        raise InvalidArgumentError("Truncated graph stream.")
    compressed = input_stream.read_bytes(compressed_length)
    try:
        varint_data = decode_stream(RangeCodec(), compressed, varint_length)
    except InvalidStateError as exception:
        raise InvalidArgumentError("Invalid graph stream payload.") from exception
    varint_input = ByteArrayBitInputStream(varint_data)
    degrees = [0] * vertex_count
    total = 0
    for vertex in range(vertex_count):
        degree = _read_unsigned(varint_input)
        if degree < 0 or degree > vertex_count or total + degree > directed_count:
            raise InvalidArgumentError("Invalid graph degree.")
        degrees[vertex] = degree
        total += degree
    if total != directed_count:
        raise InvalidArgumentError("Graph degree sum does not match edge count.")
    adjacency: list[list[int]] = []
    for degree in degrees:
        row = [0] * degree
        previous = -1
        for index in range(degree):
            delta = _read_unsigned(varint_input)
            if delta < 1 or delta > vertex_count or previous + delta >= vertex_count:
                raise InvalidArgumentError("Invalid graph adjacency delta.")
            previous += delta
            row[index] = previous
        adjacency.append(row)
    return adjacency


def run() -> Result:
    """Run the Morton-ordered CSR teapot graph compression demo."""

    mesh = TeapotObj.load()
    vertex_count = len(mesh.vertices)
    unordered: list[set[int]] = [set() for _ in range(vertex_count)]
    for face in mesh.faces:
        for edge in range(3):
            first = face[edge]
            second = face[(edge + 1) % 3]
            if first == second:
                continue
            unordered[first].add(second)
            unordered[second].add(first)
    order = _morton_order(mesh.vertices)
    new_index = [0] * vertex_count
    for index, vertex in enumerate(order):
        new_index[vertex] = index
    adjacency: list[list[int]] = []
    directed_count = 0
    for vertex in order:
        remapped = sorted(new_index[neighbor] for neighbor in unordered[vertex])
        adjacency.append(remapped)
        directed_count += len(remapped)
    encoded = encode(adjacency, directed_count)
    decoded = decode(encoded)
    round_trip = len(decoded) == len(adjacency)
    for index in range(len(adjacency)):
        if not round_trip:
            break
        round_trip = adjacency[index] == decoded[index]
    raw_bytes = vertex_count * 4 + directed_count * 4
    return Result(
        vertex_count=vertex_count,
        triangle_count=len(mesh.faces),
        undirected_edge_count=directed_count // 2,
        directed_adjacency_count=directed_count,
        raw_bytes=raw_bytes,
        compressed_bytes=len(encoded),
        round_trip=round_trip,
    )


__all__ = ["MAGIC", "Result", "decode", "encode", "run"]
