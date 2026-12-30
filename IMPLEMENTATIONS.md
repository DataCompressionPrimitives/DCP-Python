# Implementations

This document tracks the Python primitive surface. The core bit/IO/utility layer is implemented; the remaining primitive surface is being ported
from [DCP-Java](https://github.com/DataCompressionPrimitives/DCP-Java) and
[DCP-Rust](https://github.com/DataCompressionPrimitives/DCP-Rust); links below
will be filled in as each primitive lands with tests.

| Area | Python module | Status |
|---|---|---|
| Bit I/O, streams and metrics | [`dcp.io`](dcp/io/__init__.py), [`dcp.io.impl`](dcp/io/impl/__init__.py) | Implemented |
| Bits, bit buffers, codec contracts and hints | [`dcp.entities.bit`](dcp/entities/bit/__init__.py) | Implemented |
| Shared bit, ZigZag and SplitMix64 utilities | [`dcp.util`](dcp/util/__init__.py) | Implemented |
| Fixed and variable-length integers | `dcp.entities.primitives` | Planned |
| Arrays, maps and objects | `dcp.entities.array`, `dcp.entities.object` | Planned |
| Entropy and statistical codecs | `dcp.entities.entropy`, `dcp.entities.codes` | Planned |
| Dictionary and columnar codecs | `dcp.entities.codes` | Planned |
| Transforms, integrity and containers | `dcp.entities.transform`, `dcp.entities.integrity` | Planned |
| Signal, lossy, learned and succinct | `dcp.entities.signal`, `dcp.entities.lossy`, `dcp.entities.succinct` | Planned |
| Graphics, video, audio and radio | `dcp.entities.graphics`, `dcp.entities.video`, `dcp.entities.audio`, `dcp.entities.radio` | Planned |
| Examples and fixtures | `examples/` | Planned |

See the organization [Primitive Catalogue](https://datacompressionprimitives.github.io/implementations.html)
for the language-agnostic checklist.
