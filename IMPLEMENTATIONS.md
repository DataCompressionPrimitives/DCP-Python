# Implementations

This document tracks the Python primitive surface. The library mirrors
[DCP-Java](https://github.com/DataCompressionPrimitives/DCP-Java) and
[DCP-Rust](https://github.com/DataCompressionPrimitives/DCP-Rust) with an
idiomatic Pythonic API and matching wire behaviour.

| Area | Python module | Status |
|---|---|---|
| Bit I/O, streams and metrics | [`dcp.io`](dcp/io/__init__.py), [`dcp.io.impl`](dcp/io/impl/__init__.py) | Implemented |
| Bits, bit buffers, codec contracts and hints | [`dcp.entities.bit`](dcp/entities/bit/__init__.py) | Implemented |
| Shared bit, ZigZag and SplitMix64 utilities | [`dcp.util`](dcp/util/__init__.py) | Implemented |
| Fixed and variable-length integers, big integers/decimals | [`dcp.entities.primitives`](dcp/entities/primitives/__init__.py) | Implemented |
| Entropy models and arithmetic coding engine | [`dcp.entities.entropy`](dcp/entities/entropy/__init__.py) | Implemented |
| Statistical, prefix and contextual codecs | [`dcp.entities.codes.statistical`](dcp/entities/codes/statistical/__init__.py) | Implemented |
| Dictionary, LZ, columnar, transport, symbol and bitmap codecs | [`dcp.entities.codes.dictionary`](dcp/entities/codes/dictionary/__init__.py) | Implemented |
| Public codec catalogue re-exports | [`dcp.entities.codes`](dcp/entities/codes/__init__.py) | Implemented |
| Arrays, maps and objects | [`dcp.entities.array`](dcp/entities/array/__init__.py), [`dcp.entities.object`](dcp/entities/object/__init__.py) | Implemented |
| Iterators | [`dcp.entities.iterator`](dcp/entities/iterator/__init__.py) | Implemented |
| Symbol model, tries, tables and sequence codec | [`dcp.entities.symbol`](dcp/entities/symbol/__init__.py) | Implemented |
| Transforms and transform graph codecs | [`dcp.entities.transform`](dcp/entities/transform/__init__.py) | Implemented |
| Integrity (Crc, Sha256) | [`dcp.entities.integrity`](dcp/entities/integrity/__init__.py) | Implemented |
| Seekable chunk container | [`dcp.entities.bit.seekable_chunk_codec`](dcp/entities/bit/seekable_chunk_codec.py) | Implemented |
| Rank/select, wavelet trees and compressed queries | [`dcp.entities.succinct`](dcp/entities/succinct/__init__.py) | Implemented |
| Signal transforms | [`dcp.entities.signal`](dcp/entities/signal/__init__.py) | Implemented |
| Lossy, quantization and tensor primitives | [`dcp.entities.lossy`](dcp/entities/lossy/__init__.py) | Implemented |
| Specialized primitives | [`dcp.entities.specialized`](dcp/entities/specialized/__init__.py) | Implemented |
| Graphics and 3D primitives | [`dcp.entities.graphics`](dcp/entities/graphics/__init__.py) | Implemented |
| Video primitives | [`dcp.entities.video`](dcp/entities/video/__init__.py) | Implemented |
| Audio primitives | [`dcp.entities.audio`](dcp/entities/audio/__init__.py) | Implemented |
| Radio primitives | [`dcp.entities.radio`](dcp/entities/radio/__init__.py) | Implemented |
| Runnable examples and fixture tests | [`examples`](examples/README.md), [`dcp/tests/examples`](dcp/tests/examples/__init__.py) | Implemented |

See the organization [Primitive Catalogue](https://datacompressionprimitives.github.io/implementations.html)
for the language-agnostic checklist.
