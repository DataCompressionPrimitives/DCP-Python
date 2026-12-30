# Data Compression Primitives (DCP) for Python

**DCP-Python** is the Python implementation of the Data Compression Primitives
project. The PyPI distribution is `dcp-python`, the import package is `dcp`,
and the repository is [DCP-Python](https://github.com/DataCompressionPrimitives/DCP-Python).

The crate/repository naming mirrors the other DCP implementations:

| Implementation | Repository | Distribution | Import |
|---|---|---|---|
| Java | [DCP-Java](https://github.com/DataCompressionPrimitives/DCP-Java) | `org.dcp:dcp-java` | `org.dcp` |
| Rust | [DCP-Rust](https://github.com/DataCompressionPrimitives/DCP-Rust) | [`dcp-rust`](https://crates.io/crates/dcp-rust) | `dcp` |
| Python | [DCP-Python](https://github.com/DataCompressionPrimitives/DCP-Python) | `dcp-python` | `dcp` |

## Status

The project uses the DCP Python packaging and testing template aligned with
DCP practices: `pyproject.toml` (PEP 621, setuptools, dynamic version from
`dcp.__version__`), `Pipfile`, a cross-platform `Makefile`, pre-commit hooks,
pytest with branch coverage, ruff formatting/linting and mypy typing checks.

The bit I/O layer, bit values/buffers, stream contracts and shared bit/ZigZag/
SplitMix64 utilities are implemented with tests. The remaining primitive surface
is being ported to match [DCP-Java](https://github.com/DataCompressionPrimitives/DCP-Java)
and [DCP-Rust](https://github.com/DataCompressionPrimitives/DCP-Rust).

## Development

Requirements: Python 3.10+ and Pipenv.

```sh
make install          # create pipenv env and install -e ".[dev]"
make test             # pytest with branch coverage and JUnit XML
make lint             # ruff format/check, mypy, pre-commit
make format           # apply formatting and safe fixes
make build            # build wheel and sdist into dist/
make publish          # upload dist/* to PyPI using PYPI_TOKEN
```

Packaging details live in [pyproject.toml](pyproject.toml) and the Pipenv
definitions in [Pipfile](Pipfile). The test suite lives in `dcp/tests/` and is
run from the source tree with an editable install.

## License

MIT License. See [LICENSE.md](LICENSE.md).
