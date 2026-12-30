"""Immutable 2D splat attribute atlas with per-channel wavelet transforms."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.entities.graphics.gaussian_splat_lod import Splat
from dcp.entities.signal import lift53_forward, lift53_inverse
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError


class SplatAttributeAtlas:
    """Immutable attribute planes for Gaussian splats."""

    def __init__(
        self,
        width: int,
        height: int,
        channels: int,
        planes: Sequence[Sequence[float]],
    ) -> None:
        if width <= 0 or height <= 0:
            raise InvalidArgumentError("Atlas dimensions must be positive.")
        if channels <= 0:
            raise InvalidArgumentError("Atlas channel count must be positive.")
        if planes is None or len(planes) != channels:
            raise InvalidArgumentError("Atlas plane count must match channels.")
        pixel_count = width * height
        copied: list[tuple[float, ...]] = []
        for plane in planes:
            if plane is None or len(plane) != pixel_count:
                raise InvalidArgumentError("Atlas plane has invalid length.")
            copied.append(tuple(float(value) for value in plane))
        self._width = width
        self._height = height
        self._channels = channels
        self._planes = tuple(copied)

    @classmethod
    def from_splats(cls, splats: Sequence[Splat]) -> "SplatAttributeAtlas":
        """Pack splat attributes into ten padded planar channels."""

        if splats is None:
            raise InvalidArgumentError("Splats must not be null.")
        width = 1
        while width * width < max(1, len(splats)):
            width <<= 1
        height = max(1, (len(splats) + width - 1) // width)
        planes = [[0.0] * (width * height) for _ in range(10)]
        for index in range(len(splats)):
            splat = splats[index]
            if splat is None:
                raise InvalidArgumentError("Splat must not be null.")
            position = splat.position
            scale = splat.scale
            harmonics = splat.spherical_harmonics
            for axis in range(3):
                planes[axis][index] = position[axis]
                planes[3 + axis][index] = scale[axis]
            planes[6][index] = splat.opacity
            for harmonic in range(min(3, len(harmonics))):
                planes[7 + harmonic][index] = harmonics[harmonic]
        return cls(width, height, 10, planes)

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def channels(self) -> int:
        return self._channels

    def plane(self, channel: int) -> tuple[float, ...]:
        if channel < 0 or channel >= self._channels:
            raise IndexOutOfBoundsError(f"Atlas channel out of range: {channel}")
        return self._planes[channel]

    def wavelet_forward(self) -> "SplatAttributeAtlas":
        return self._transform(forward=True)

    def wavelet_inverse(self) -> "SplatAttributeAtlas":
        return self._transform(forward=False)

    def _transform(self, forward: bool) -> "SplatAttributeAtlas":
        result: list[tuple[float, ...]] = []
        for plane in self._planes:
            if len(plane) % 2 != 0:
                result.append(plane)
                continue
            transformed = lift53_forward(plane) if forward else lift53_inverse(plane)
            result.append(tuple(float(value) for value in transformed))
        return SplatAttributeAtlas(self._width, self._height, self._channels, result)
