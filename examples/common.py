"""Shared helpers for runnable DCP-Python examples and fixture tests."""

from __future__ import annotations

from pathlib import Path

_RESOURCES = Path(__file__).resolve().parent / "resources"


def fixture_path(relative: str) -> Path:
    """Return the path of a public fixture under ``examples/resources``."""

    return _RESOURCES / relative
