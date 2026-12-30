# DCP-Python examples

Runnable example logic and fixture-backed tests live in the top-level
`examples/` package. Tests live in `dcp/tests/examples/` and run as part of
`make test` / `cargo`-style `pipenv run pytest dcp/tests`.

## Inventory

| Example | Python module | Notes |
|---|---|---|
| DNA | `examples.dna` | Real TP53 fragment `NM_000546.6:1-500`; unique symbols via `SymbolMultiton` / `SymbolIterator` and `SymbolSequenceCodec` |
| PNG decode | `examples.image.png_decoder` / `png_decoding_example` | Non-interlaced 8-bit grayscale, RGB and RGBA PNG; validates CRC and filters; stdlib `zlib` inflate |
| JPEG encode | `examples.image.jpeg_encoder` / `jpeg_encoding_example` | Baseline grayscale JPEG with DCT, quantization, standard Huffman tables and bit stuffing |
| JPEG 2000 | `examples.image.jpeg2000_example` / `jpeg2000_encoder` | Simplified JPEG 2000-style grayscale codec using CDF 9/7 lifting DWT, quantization and range coding |
| LVQ image | `examples.image.lvq_image_example` | Adaptive LVQ codebook and index stream |
| MP3 audio | `examples.audio.mp3_audio_example` | Simplified 576-sample-granule MP3-style pipeline with DCT, quantization and adaptive range coding |
| MP4 video | `examples.video.mp4_bp_frame_example` | I/B/P GOP with motion prediction, LZ/range residuals, coding vs display order |
| VVC video | `examples.video.vvc_frame_example` / `vvc_frame_codec` | Simplified VVC-style intra frame with quadtree, intra prediction, DCT quantization, range coding and deblocking |
| Next-gen video | `examples.video.next_gen_video_example` | MP4 B/P GOPs + VVC intra frames with temporal latent conditioning, blended refresh and film-grain side channel |
| Audio/radio | `examples.radio.next_gen_radio_audio_example` | Factorized + semantic-first multi-scale RVQ, progressive hints, sinusoidal vocoder, APRS Base-91, FT8 CRC/LDPC and LT fountain coding |
| Shared-dictionary telemetry | `examples.radio.shared_dictionary_telemetry_example` | Baseline dictionary plus sparse residual frames through RFC 9842 DCZ/DCB framing |
| Codec showcase | `examples.codec_showcase_example` | Core and extended byte codecs on synthetic/public payloads plus actual MP4/VVC/JPEG 2000 files |
| Teapot mesh | `examples.graphics.teapot_mesh_compression_example` | Utah teapot OBJ load, Morton ordering and frame-of-reference compression |
| Teapot splat LOD | `examples.graphics.teapot_splat_lod_example` | Teapot vertices as Gaussian splats: Morton clusters, residuals and wavelet attribute atlas |
| Teapot graph | `examples.graphics.teapot_graph_compression_example` | Composable graph compression on teapot faces: Morton order, CSR adjacency, delta varints and range coding |
| Splat fountain LOD | `examples.graphics.teapot_splat_fountain_example` | Splat cluster parents/residuals as progressive fountain symbols |
| Event-camera Morton | `examples.graphics.event_camera_morton_example` | Sparse event stream, 3D Morton ordering, quadtree timestamp deltas and prefix coherence |
| Tensor-train coordinate | `examples.learned.tensor_train_coordinate_example` | Quantized TT cores, packing and contraction queries |
| SIREN coordinate | `examples.learned.siren_coordinate_example` | Quantized SIREN coordinate model training/evaluation |

Shared helpers: `examples.example_metrics` (`psnr`, `snr`, `relative_error`),
`examples.example_streams` (codec adapters and varints) and
`examples.common.fixture_path`.

## Run and test

```sh
pipenv run pytest dcp/tests
pipenv run pytest dcp/tests/examples
make test
```

Example runners return frozen summary dataclasses and expose format-specific
helpers, so they can be called directly from tests and other Python programs.

## Public datasets

Fixtures mirror DCP-Java/DCP-Rust under `examples/resources/public/`:

- PNGSuite `basn2c08.png` from libpng.
- libjpeg-turbo `testorig.jpg`.
- Google Speech Commands v2 `bed.wav`.
- PhotoPrism MP4/H.264 (`90rotation.mp4`) and VVC/H.266 (`bbb_360p.vvc`) samples.
- OpenJPEG-generated JPEG 2000 codestream `gray.j2k`.
- Utah teapot OBJ (`model/teapot.obj`).
- NCBI RefSeq TP53 transcript fragment `NM_000546.6:1-500` embedded in the DNA example.

See `resources/public/README.md` for URLs and attribution.

## Scope

These examples are realistic, testable demonstrations of DCP usage rather than
full production MP3/MP4/JPEG/PNG SDKs. JPEG encoding is baseline 8-bit
grayscale; JPEG 2000 is a simplified wavelet example codec; PNG decoding covers
non-interlaced 8-bit color types 0, 2 and 6; MP3/VVC/MP4 examples are simplified
DCP pipelines using library primitives, not compliant bitstream/container
encoders.
