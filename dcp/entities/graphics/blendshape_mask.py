"""Mutual-exclusion validation and enforcement for blendshape bitmasks."""

from __future__ import annotations

from collections.abc import Sequence

from dcp.errors import InvalidArgumentError

MASK_BITS = 32
MAXIMUM_BLENDSHAPE_COUNT = MASK_BITS - 1

ExclusiveGroup = Sequence[int]
ExclusiveGroups = Sequence[ExclusiveGroup]


def _validate(mask: int, exclusive_groups: ExclusiveGroups) -> None:
    if mask < 0:
        raise InvalidArgumentError("Mask must be non-negative.")
    if exclusive_groups is None:
        raise InvalidArgumentError("Exclusive groups must not be null.")
    for group in exclusive_groups:
        if group is None or len(group) == 0:
            raise InvalidArgumentError("Exclusive group must be non-empty.")
        seen: set[int] = set()
        for index in group:
            if index < 0 or index >= MAXIMUM_BLENDSHAPE_COUNT:
                raise InvalidArgumentError(f"Blendshape index out of range: {index}")
            if index in seen:
                raise InvalidArgumentError(f"Duplicate index in exclusive group: {index}")
            seen.add(index)


class BlendshapeMask:
    """Mutual-exclusion helpers for 32-bit blendshape masks."""

    MASK_BITS = MASK_BITS
    MAXIMUM_BLENDSHAPE_COUNT = MAXIMUM_BLENDSHAPE_COUNT

    @staticmethod
    def is_valid(mask: int, exclusive_groups: ExclusiveGroups) -> bool:
        """Return whether no exclusive group has more than one active blendshape."""

        _validate(mask, exclusive_groups)
        for group in exclusive_groups:
            active = sum(1 for index in group if mask & (1 << index))
            if active > 1:
                return False
        return True

    @staticmethod
    def enforce(mask: int, exclusive_groups: ExclusiveGroups) -> int:
        """Clear conflicting higher-index blendshapes within each exclusive group."""

        _validate(mask, exclusive_groups)
        result = mask
        for group in exclusive_groups:
            selected = -1
            for index in group:
                if result & (1 << index):
                    if selected == -1:
                        selected = index
                    else:
                        result &= ~(1 << index)
        return result

    @staticmethod
    def combine(first_mask: int, second_mask: int, exclusive_groups: ExclusiveGroups) -> int:
        """Combine two masks, enforcing mutual-exclusion groups on the union."""

        if first_mask < 0 or second_mask < 0:
            raise InvalidArgumentError("Masks must be non-negative.")
        return BlendshapeMask.enforce(first_mask | second_mask, exclusive_groups)
