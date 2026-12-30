"""Symplectic Euler particle trajectory integrator with energy and momentum diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, Union, runtime_checkable

from dcp.errors import InvalidArgumentError


@runtime_checkable
class Acceleration(Protocol):
    """Position-dependent acceleration provider."""

    def accelerate(self, step: int, dimension: int, positions: Sequence[float]) -> float:
        """Return acceleration for ``dimension`` at positions and step."""


AccelerationFn = Callable[[int, int, Sequence[float]], float]
AccelerationLike = Union[Acceleration, AccelerationFn]


@dataclass(frozen=True)
class Result:
    """Immutable trajectory result and initial/final diagnostics."""

    positions: tuple[float, ...]
    velocities: tuple[float, ...]
    initial_energy: float
    final_energy: float
    initial_momentum: float
    final_momentum: float


def simulate(
    initial_positions: Sequence[float] | None,
    initial_velocities: Sequence[float] | None,
    steps: int,
    time_step: float,
    acceleration: AccelerationLike | None,
) -> Result:
    """Integrate positions and velocities with symplectic Euler updates."""

    if initial_positions is None or initial_velocities is None:
        raise InvalidArgumentError("Initial positions and velocities must not be null.")
    if len(initial_positions) != len(initial_velocities):
        raise InvalidArgumentError("Positions and velocities must have equal lengths.")
    if steps < 0:
        raise InvalidArgumentError("Steps must be non-negative.")
    if not (time_step > 0.0) or math.isinf(time_step):
        raise InvalidArgumentError("Time step must be positive and finite.")
    if acceleration is None:
        raise InvalidArgumentError("Acceleration must not be null.")
    dimensions = len(initial_positions)
    positions = [float(value) for value in initial_positions]
    velocities = [float(value) for value in initial_velocities]
    initial_energy = _kinetic_energy(velocities) + _potential_energy(positions, acceleration, 0)
    initial_momentum = _momentum(velocities)
    for step in range(steps):
        for dimension in range(dimensions):
            velocities[dimension] += _accelerate(acceleration, step, dimension, positions) * time_step
        for dimension in range(dimensions):
            positions[dimension] += velocities[dimension] * time_step
    final_energy = _kinetic_energy(velocities) + _potential_energy(positions, acceleration, steps)
    final_momentum = _momentum(velocities)
    return Result(
        tuple(positions),
        tuple(velocities),
        initial_energy,
        final_energy,
        initial_momentum,
        final_momentum,
    )


def _accelerate(
    acceleration: AccelerationLike,
    step: int,
    dimension: int,
    positions: list[float],
) -> float:
    if isinstance(acceleration, Acceleration):
        return float(acceleration.accelerate(step, dimension, positions))
    return float(acceleration(step, dimension, positions))


def _kinetic_energy(velocities: Sequence[float]) -> float:
    energy = 0.0
    for velocity in velocities:
        energy += 0.5 * velocity * velocity
    return energy


def _potential_energy(
    positions: list[float],
    acceleration: AccelerationLike,
    step: int,
) -> float:
    energy = 0.0
    for dimension in range(len(positions)):
        energy += -0.5 * positions[dimension] * _accelerate(acceleration, step, dimension, positions)
    return energy


def _momentum(velocities: Sequence[float]) -> float:
    momentum = 0.0
    for velocity in velocities:
        momentum += velocity
    return momentum


__all__ = ["Acceleration", "AccelerationFn", "AccelerationLike", "Result", "simulate"]
