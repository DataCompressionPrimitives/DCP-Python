# Changelog

All notable changes to DCP-Python are documented in this file.

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.2.0] - 2026

### Added
- Complete Python parity port of the DCP-Java / DCP-Rust library: primitives,
  bit streams, entropy and statistical codecs, dictionary/columnar/transport
  codecs, transforms, integrity, containers, symbols, succinct structures,
  signal, lossy, specialized, graphics, video, audio and radio packages.
- Runnable examples and fixture-backed tests for DNA, PNG, JPEG, JPEG 2000,
  LVQ, MP3-style audio, MP4/VVC/next-gen video, Utah teapot mesh/splat/graph,
  shared-dictionary telemetry, event-camera Morton, tensor-train and SIREN.
- Python typing marker `dcp/py.typed` with mypy checks and branch coverage
  across the library test suite.

### Changed
- Fixed a parallel `SeekableChunkCodec.encode` race by passing immutable bytes
  slices to worker threads instead of sharing a memoryview.

## [0.1.0] - 2026

### Added
- Initial `dcp-python` project scaffold: PEP 621 `pyproject.toml` with dynamic
  version, Pipenv development environment, cross-platform Makefile,
  pre-commit/ruff/mypy checks and pytest branch-coverage setup.
- CI test matrix for Python 3.10-3.14 and tag-driven PyPI release workflow.
- Pythonic bit/IO/utility foundation.
