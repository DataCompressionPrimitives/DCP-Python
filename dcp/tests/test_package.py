"""Package metadata tests."""

from __future__ import annotations

import dcp


def test_package_version_is_declared() -> None:
    assert dcp.__version__
    assert isinstance(dcp.__version__, str)
    parts = dcp.__version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)
