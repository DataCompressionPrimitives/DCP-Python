"""Order-2 real spherical-harmonic lightmap probe."""

from __future__ import annotations

import math
from collections.abc import Sequence

from dcp.errors import InvalidArgumentError


class SphericalHarmonicProbe:
    """Immutable probe holding nine real spherical-harmonic coefficients."""

    COEFFICIENT_COUNT = 9

    def __init__(self, coefficients: Sequence[float]) -> None:
        if coefficients is None or len(coefficients) != self.COEFFICIENT_COUNT:
            raise InvalidArgumentError("Spherical-harmonic probe requires 9 coefficients.")
        for coefficient in coefficients:
            if not math.isfinite(coefficient):
                raise InvalidArgumentError("Probe coefficients must be finite.")
        self._coefficients = tuple(float(coefficient) for coefficient in coefficients)

    @property
    def coefficients(self) -> tuple[float, ...]:
        return self._coefficients

    def evaluate(self, x: float, y: float, z: float) -> float:
        """Evaluate irradiance along a direction, normalizing it internally."""

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise InvalidArgumentError("Probe direction must be finite.")
        length = math.sqrt(x * x + y * y + z * z)
        if length == 0.0:
            raise InvalidArgumentError("Probe direction must be non-zero.")
        nx = x / length
        ny = y / length
        nz = z / length
        c = self._coefficients
        value = c[0] * 0.28209479177387814
        value += c[1] * 0.4886025119029199 * ny
        value += c[2] * 0.4886025119029199 * nz
        value += c[3] * 0.4886025119029199 * nx
        value += c[4] * 1.0925484305920792 * nx * ny
        value += c[5] * 1.0925484305920792 * ny * nz
        value += c[6] * 0.31539156525252005 * (3.0 * nz * nz - 1.0)
        value += c[7] * 1.0925484305920792 * nx * nz
        value += c[8] * 0.5462742152960396 * (nx * nx - ny * ny)
        return value
