# Data Compression Primitives (DCP) for Python

[![CI](https://github.com/DataCompressionPrimitives/DCP-Python/actions/workflows/ci.yml/badge.svg)](https://github.com/DataCompressionPrimitives/DCP-Python/actions/workflows/ci.yml)
[![Release](https://github.com/DataCompressionPrimitives/DCP-Python/actions/workflows/release.yml/badge.svg)](https://github.com/DataCompressionPrimitives/DCP-Python/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)

**DCP-Python** is the Python implementation of the Data Compression Primitives
project. It mirrors the full DCP-Java / DCP-Rust primitive surface with an
idiomatic, typed Python API: streaming bit I/O, variable-length integer codes,
symbol and array containers, entropy and dictionary codecs, transforms,
domain primitives, examples and fixture-backed tests.

The PyPI distribution is **`dcp-python`** and the import package is **`dcp`**.
The repository is [DCP-Python](https://github.com/DataCompressionPrimitives/DCP-Python).
The crate is licensed under the MIT License.

| Implementation | Repository | Distribution | Import |
|---|---|---|---|
| Java | [DCP-Java](https://github.com/DataCompressionPrimitives/DCP-Java) | `org.dcp:dcp-java` | `org.dcp` |
| Rust | [DCP-Rust](https://github.com/DataCompressionPrimitives/DCP-Rust) | [`dcp-rust`](https://crates.io/crates/dcp-rust) | `dcp` |
| Python | [DCP-Python](https://github.com/DataCompressionPrimitives/DCP-Python) | [`dcp-python`](https://pypi.org/project/dcp-python/) | `dcp` |

[Developing](DEVELOP.md) | [Implementations](IMPLEMENTATIONS.md) | [Examples](examples/README.md) | [License](LICENSE.md)

## Installation

```sh
pip install dcp-python
```

Requires Python 3.10+. The library has no runtime dependencies.

## Quick start

```python
from dcp.entities.primitives import EliasGammaInteger
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

value = EliasGammaInteger(13)
output = ByteArrayBitOutputStream()
value.write_to(output)
encoded = output.to_bytes()

decoded = EliasGammaInteger.read_from(ByteArrayBitInputStream(encoded))
assert decoded.value == 13
```

Byte-oriented codecs are instances implementing
`BitStreamCodec[Optional[int]]`:

```python
from dcp.entities.codes import HuffmanCodec
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream

codec = HuffmanCodec()
data = b"compression primitives"

out = ByteArrayBitOutputStream()
codec.encode_to(out, ByteArrayBitInputStream(data), len(data))
compressed = out.to_bytes()

restored = ByteArrayBitOutputStream()
codec.decode_from(ByteArrayBitInputStream(compressed), restored, len(data))
assert restored.to_bytes() == data
```

Streams are context managers; `BitOutputStream.close()` flushes trailing bits,
and `metrics` exposes live `BitStreamMetrics` counters. Byte-array inputs accept
`bytes`, `bytearray` or `memoryview`; `ChannelBitInputStream` /
`ChannelBitOutputStream` wrap binary streams.

## What is included

| Area | Modules |
|---|---|
| Bit I/O and metrics | `dcp.io`, `dcp.io.impl` (byte-array, binary-stream and mock streams) |
| Bits, hints, codec contracts | `dcp.entities.bit` (`Bit`, `BitBuffer`, `BitStreamCodec`, `BitStreamCodecSupport`, `ProgressiveHint`, `SeekableChunkCodec`) |
| Fixed and variable-length integers | `dcp.entities.primitives` (Integer, UnsignedInteger, Decimal, VarUnsigned, Base-128 varint, Unary, Golomb family, Rice, Elias, Fibonacci, Boldi-Vigna, Comma, Escape, Even-Rodeh, Levenstein, Start-Stop, Taboo, big integers/decimals) |
| Entropy and statistical codecs | `dcp.entities.entropy`, `dcp.entities.codes` (Huffman, canonical/adaptive Huffman, Shannon-Fano, Tunstall, Arithmetic, Range, ANS, interleaved ANS, tANS, ACB, CABAC, DMC, CTW, PPM, N-gram, BWT, token arithmetic, latent models/codecs) |
| Dictionary, columnar, symbol and transport codecs | `dcp.entities.codes` (RLE, MTF, Delta, FOR, ByteStreamSplit, ALP, LZ77/LZ/LZW, BPE, Snappy, Zstandard, Brotli, FSST, RoaringBitmap, Morse, Varicode, Smaz, VariableName, RFC 9842 DCB/DCZ and shared-dictionary transport) |
| Arrays, objects, iterators, symbols | `dcp.entities.array`, `dcp.entities.object`, `dcp.entities.iterator`, `dcp.entities.symbol` |
| Transforms and integrity | `dcp.entities.transform`, `dcp.entities.integrity` (`Crc` CRC-32/FT8, pure-Python `Sha256`) |
| Signal and specialized primitives | `dcp.entities.signal`, `dcp.entities.specialized` |
| Lossy and learned primitives | `dcp.entities.lossy` |
| Graphics, video, audio and radio | `dcp.entities.graphics`, `dcp.entities.video`, `dcp.entities.audio`, `dcp.entities.radio` |
| Succinct structures and queries | `dcp.entities.succinct` |
| Examples and public fixtures | `examples/` (DNA, PNG/JPEG/JPEG 2000/LVQ, MP3-style audio, VVC/MP4/next-gen video, teapot mesh/splat/graph, shared-dictionary telemetry, event camera, tensor-train, SIREN, codec showcase) |

See [IMPLEMENTATIONS.md](IMPLEMENTATIONS.md) for the checklist and module links.

## Pythonic design

The Python port follows DCP concepts, algorithms, wire formats and validation
rules, with an idiomatic surface:

- snake_case functions/methods, PascalCase classes, `@dataclass` value objects
  and `Enum`/`IntEnum` tags;
- `abc.ABC` stream/codec contracts with context managers, properties, dunder
  methods and `bytes`/`bytearray`/`memoryview` where natural;
- errors from `dcp.errors` subclass `ValueError`, `IndexError` or `RuntimeError`;
- immutable hints and validated constructors; stateless codecs unless
  documented otherwise;
- strict type annotations (`dcp/py.typed`), checked with mypy in CI.

See [DEVELOP.md](DEVELOP.md) for packaging, style, testing and release
conventions.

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

Because pre-commit hooks use the pipenv environment, run `pipenv run git
commit` (or activate the venv) so the hooks find their executables.

## License

MIT License. See [LICENSE.md](LICENSE.md).
