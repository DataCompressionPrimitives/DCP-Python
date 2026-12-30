# Developing DCP-Python

This document describes the Python packaging, testing and engineering workflow.
The language-agnostic DCP engineering guide is published by the organization
site; this file records the Python-specific practices.

## Python style

Write idiomatic Python first, while preserving DCP's concepts, wire formats and
validation behaviour. This is a port of the DCP model, not a Java-to-Python
transliteration.

- **Public API:** snake_case functions and methods, PascalCase classes, module
  constants in UPPER_SNAKE_CASE. Prefer Python names over Java names:
  `read_from` / `write_to`, `from_bool` / `from_str`, `size_in_bits` properties
  and `value` properties instead of `getValue()` style accessors.
- **Data and enums:** use `@dataclass` for small immutable value objects
  (`frozen=True` for hints/configuration values) and `IntEnum`/`Enum` for bit
  and format tags instead of hand-written constant classes.
- **Protocols and inheritance:** use `abc.ABC` for streaming contracts and
  `typing.Protocol`/`runtime_checkable` only where structural typing is more
  natural. Keep codec state stateless unless documented otherwise.
- **Pythonic containers:** accept and return built-in types where natural:
  `bytes`, `bytearray`, `memoryview`, `list`, `tuple`, iterators and generators.
  Implement dunder methods (`__len__`, `__iter__`, `__getitem__`, `__bytes__`,
  `__enter__`/`__exit__`) instead of Java-style helper methods.
- **Errors:** raise the DCP error types from `dcp.errors`; they subclass the
  closest built-in (`ValueError`, `IndexError`, `RuntimeError`) so standard
  `except` clauses work. Validate eagerly and fail with a clear message.
- **Hints and functions:** make hint/value objects immutable and validated at
  construction. Put pure stateless helpers in module functions or `@staticmethod`
  helpers; avoid empty utility classes just to mirror Java.
- **Compatibility:** source supports Python 3.10+ (the oldest version supported
  by the current pytest/mypy toolchain), uses
  `from __future__ import annotations` and `typing` annotations so the public
  API is typed (`dcp/py.typed`). Keep wire-compatible algorithms identical to
  DCP-Java and DCP-Rust; idiomatic surface polish must not change encoded bits.
- **Readability:** prefer small focused functions, early validation returns and
  descriptive names. Avoid clever one-liners where a short readable expression
  or loop is clearer. Comments explain non-obvious constraints, not the language.

## Toolchain and packaging

- **Pipenv** manages the development virtualenv and dev dependencies
  (`Pipfile`). Install/sync with `make install` (`pipenv run pip install -e
  ".[dev]"`). `Pipfile.lock` is intentionally not committed, matching the
  DCP Python template practice; CI resolves from `pyproject.toml`.
- **PEP 621 `pyproject.toml`** is the single source of package metadata:
  distribution `dcp-python`, import package `dcp`, dynamic version from
  `dcp.__version__`, MIT license, typed package marker (`dcp/py.typed`), and
  optional `dev` dependencies.
- **setuptools** is the build backend (`pip install -e ".[dev]"`,
  `python -m build`). `setup.py` is a compatibility shim only; all metadata
  lives in `pyproject.toml`.
- **No runtime dependencies** are required by the library. Examples and tests
  may use the standard library; fixture-based examples that need zlib use only
  the standard library (`zlib`) where possible.
- The package is flat-layout (`dcp/` at repository root) matching the DCP
  Python template. Tests live inside the package at `dcp/tests/` (excluded from
  built distributions) so `pipenv run pytest dcp/tests` works from source.

## Make targets

| Target | Purpose |
|---|---|
| `make install` | Create the pipenv env, install `-e ".[dev]"`, install pre-commit hooks |
| `make test` / `make pytest` | Run pytest with branch coverage, terminal report, HTML report and JUnit XML |
| `make unit-tests` | Run `dcp/tests/unit` only |
| `make format` | `ruff format dcp`, `ruff check --fix dcp`, then pre-commit |
| `make lint` | `ruff format --check`, `ruff check`, `mypy dcp`, then pre-commit |
| `make build` | Clean `dist/` and build wheel + sdist via `python -m build` |
| `make publish-test` / `make publish` | Upload with twine to TestPyPI / PyPI (`PYPI_TOKEN`) |
| `make clean` | Remove the virtualenv and build/test artifacts |
| `make help` | List available targets |

## Testing practices

- `pyproject.toml` configures `testpaths = ["dcp/tests"]`.
- Every test file is named `test_*.py` (enforced by the pre-commit
  `name-tests-test` hook); shared fixtures live in `dcp/tests/conftest.py`.
- Coverage is branch coverage over `dcp` with configured `fail_under = 80.0`;
  tests are omitted from coverage.
- `make test` writes `junit_xml_test_report.xml` and `htmlcov/` (both
  git-ignored).
- Test names should describe the component/behaviour, and tests should cover
  roundtrips, boundary values, malformed inputs, hint/prefix contracts and
  known-answer vectors where standards or the Java reference define them.
- Use `dcp/tests/helpers.py` for shared test helpers rather than duplicating
  encode/decode roundtrip logic.

## Linting and typing

- **ruff** handles formatting (`ruff format dcp`) and linting (`ruff check dcp`)
  with line length 120, target Python 3.10 and rules `E, F, W, I`.
- **mypy** runs on `dcp` with strict function annotations
  (`disallow_untyped_defs`, `disallow_incomplete_defs`) and Python 3.10 target.
  Public modules include `dcp/py.typed`.
- **pre-commit** runs ruff, mypy, general safety hooks and a local pytest hook
  (`pipenv run pytest dcp/tests`). Hooks use `language: system` so they run the
  copies inside the pipenv environment; use `make precommit` / `make lint`.

## CI and release

- `.github/workflows/ci.yml` runs Python 3.10 through 3.14: install
  `-e ".[dev]"`, check formatting/lint/types, run tests with coverage, and
  build wheel/sdist.
- `.github/workflows/release.yml` is tag-driven (`v*.*.*`): it validates and
  builds the distributions, publishes to PyPI with `PYPI_TOKEN` when the secret
  is configured, and creates a GitHub release with the wheel, sdist and
  checksums.
- Local publishing uses the `PYPI_TOKEN` environment variable through
  `make publish`; never commit tokens or `.env` files.

## License

MIT License. See [LICENSE.md](LICENSE.md).
