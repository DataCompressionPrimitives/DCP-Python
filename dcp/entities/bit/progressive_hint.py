"""Immutable progressive decoding hint with optional bit and quality cutoffs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from dcp.errors import InvalidArgumentError


@dataclass(frozen=True)
class ProgressiveHint:
    """Logical unit count plus optional bit and quality-layer cutoffs."""

    logical_unit_count: int
    max_bits_to_read: int = -1
    max_quality_layer: int = -1

    UNBOUNDED_BITS = -1
    UNBOUNDED_QUALITY_LAYER = -1

    def __post_init__(self) -> None:
        if self.logical_unit_count < 0:
            raise InvalidArgumentError(f"Logical unit count must be non-negative: {self.logical_unit_count}")
        if self.max_bits_to_read < 0 and self.max_bits_to_read != self.UNBOUNDED_BITS:
            raise InvalidArgumentError(f"Max bits to read must be non-negative: {self.max_bits_to_read}")
        if self.max_quality_layer < 0 and self.max_quality_layer != self.UNBOUNDED_QUALITY_LAYER:
            raise InvalidArgumentError(f"Max quality layer must be non-negative: {self.max_quality_layer}")

    @classmethod
    def with_limits(
        cls,
        logical_unit_count: int,
        max_bits_to_read: Optional[int] = None,
        max_quality_layer: Optional[int] = None,
    ) -> "ProgressiveHint":
        return cls(
            logical_unit_count,
            cls.UNBOUNDED_BITS if max_bits_to_read is None else max_bits_to_read,
            cls.UNBOUNDED_QUALITY_LAYER if max_quality_layer is None else max_quality_layer,
        )

    @property
    def has_max_bits_to_read(self) -> bool:
        return self.max_bits_to_read >= 0

    @property
    def has_max_quality_layer(self) -> bool:
        return self.max_quality_layer >= 0

    def allows_quality_layer(self, quality_layer: int) -> bool:
        if quality_layer < 0:
            raise InvalidArgumentError(f"Quality layer must be non-negative: {quality_layer}")
        return not self.has_max_quality_layer or quality_layer <= self.max_quality_layer

    def bit_limit_reached(self, bits_read: int) -> bool:
        if bits_read < 0:
            raise InvalidArgumentError(f"Bits read must be non-negative: {bits_read}")
        return self.has_max_bits_to_read and bits_read >= self.max_bits_to_read

    def remaining_bits(self, bits_read: int) -> int:
        if bits_read < 0:
            raise InvalidArgumentError(f"Bits read must be non-negative: {bits_read}")
        if not self.has_max_bits_to_read:
            return self.UNBOUNDED_BITS
        return max(0, self.max_bits_to_read - bits_read)

    def __str__(self) -> str:
        return (
            f"ProgressiveHint(logicalUnitCount={self.logical_unit_count}, "
            f"maxBitsToRead={self.max_bits_to_read}, maxQualityLayer={self.max_quality_layer})"
        )
