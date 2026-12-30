"""Shared loader for the public Utah teapot OBJ vertex fixture."""

from __future__ import annotations

from dataclasses import dataclass

from dcp.errors import InvalidArgumentError
from examples.common import fixture_path

_TEAPOT_PATH = "public/model/teapot.obj"


@dataclass(frozen=True)
class Mesh:
    """Loaded triangle mesh with the original OBJ face count."""

    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, int, int], ...]
    face_count: int


class TeapotObj:
    """Loader for the public-domain Utah teapot OBJ fixture."""

    @staticmethod
    def load() -> Mesh:
        """Load and parse the bundled teapot OBJ resource."""

        return TeapotObj.parse(fixture_path(_TEAPOT_PATH).read_text(encoding="utf-8"))

    @staticmethod
    def parse(text: str | None) -> Mesh:
        """Parse OBJ vertex and face records, triangulating polygons."""

        if text is None:
            raise InvalidArgumentError("Teapot OBJ text must not be null.")
        vertices: list[tuple[float, float, float]] = []
        faces: list[tuple[int, int, int]] = []
        face_count = 0
        for line in text.splitlines():
            if line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    raise InvalidArgumentError("Invalid teapot vertex line.")
                vertices.append(
                    (
                        _parse_coordinate(parts[1]),
                        _parse_coordinate(parts[2]),
                        _parse_coordinate(parts[3]),
                    )
                )
            elif line.startswith("f "):
                face_count += 1
                tokens = line.split()
                polygon: list[int] = []
                for token in tokens[1:]:
                    vertex_token = token.split("/")[0]
                    try:
                        parsed = int(vertex_token)
                    except ValueError as exception:
                        raise InvalidArgumentError(f"Invalid teapot face vertex: {vertex_token}") from exception
                    vertex = len(vertices) + parsed if parsed < 0 else parsed - 1
                    if vertex < 0 or vertex >= len(vertices):
                        raise InvalidArgumentError(f"Invalid teapot face vertex: {vertex_token}")
                    polygon.append(vertex)
                for index in range(1, len(polygon) - 1):
                    faces.append((polygon[0], polygon[index], polygon[index + 1]))
        return Mesh(tuple(vertices), tuple(faces), face_count)


def _parse_coordinate(token: str) -> float:
    try:
        return float(token)
    except ValueError as exception:
        raise InvalidArgumentError(f"Invalid teapot coordinate: {token}") from exception


__all__ = ["Mesh", "TeapotObj"]
