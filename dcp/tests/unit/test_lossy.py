"""Tests for lossy transforms, quantizers, sketches, packing and sparse codecs."""

from __future__ import annotations

import math
import operator
from dataclasses import FrozenInstanceError
from functools import partial
from typing import Any, Callable, TypeVar, cast

import pytest

from dcp.entities.bit import ProgressiveHint
from dcp.entities.lossy import (
    BandingTransformer,
    BloomFilterQuantizer,
    ClusteringTransformer,
    DifferentialTransformer,
    DimensionalSampler,
    DynamicRangeTransformer,
    EigenvalueSampler,
    ExponentialRangeTransformer,
    FractalTransformer,
    GroupWiseQuantizer,
    HyperLogLog,
    JohnsonLindenstraussSketch,
    KvCacheDeltaCodec,
    MatryoshkaVectorQuantizer,
    OrthogonalBlockFloatCodec,
    PeriodicWaveTransformer,
    PolynomialEquationQuantizer,
    RegressionTransformer,
    ScalarQuantizer,
    TensorTrainPacking,
    TopKSparseDeltaCodec,
    VectorQuantizer,
)
from dcp.entities.lossy._codec_support import (
    write_double,
    write_int,
    write_unsigned,
)
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import (
    ByteArrayBitInputStream,
    ByteArrayBitOutputStream,
    MockBitOutputStream,
)

T = TypeVar("T")


def _encode(writer: Callable[[BitOutputStream], object]) -> bytes:
    output = ByteArrayBitOutputStream()
    writer(output)
    output.flush_bits()
    return output.to_bytes()


def _decode(reader: Callable[[BitInputStream], T], encoded: bytes) -> T:
    return reader(ByteArrayBitInputStream(encoded))


def _writer(*calls: Callable[[BitOutputStream], None]) -> Callable[[BitOutputStream], None]:
    def write_all(output: BitOutputStream) -> None:
        for call in calls:
            call(output)

    return write_all


def _int(value: int) -> Callable[[BitOutputStream], None]:
    return partial(write_int, value=value)


def _double(value: float) -> Callable[[BitOutputStream], None]:
    return partial(write_double, value=value)


def _unsigned(value: int, size_in_bits: int) -> Callable[[BitOutputStream], None]:
    return partial(write_unsigned, value=value, size_in_bits=size_in_bits)


def _assert_tuple_immutable(container: object, index: int, value: object) -> None:
    with pytest.raises(TypeError):
        operator.setitem(cast(Any, container), index, value)


def test_dimensional_sampler_roundtrip_and_validation() -> None:
    points = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    sampled = DimensionalSampler.sample(points, [0, 2])
    assert sampled == [[1.0, 3.0], [4.0, 6.0], [7.0, 9.0]]
    encoded = _encode(lambda out: DimensionalSampler.write_to(out, points, [0, 2]))
    decoded = _decode(DimensionalSampler.read_from, encoded)
    assert decoded == sampled
    assert _decode(DimensionalSampler.read_dimensions, encoded) == [0, 2]
    assert DimensionalSampler.flatten(sampled) == [1.0, 3.0, 4.0, 6.0, 7.0, 9.0]
    assert DimensionalSampler.flatten([]) == []
    assert DimensionalSampler.sample([], [0, 1]) == []
    assert DimensionalSampler.sample([[1.0, 2.0]], []) == [[]]

    with pytest.raises(InvalidArgumentError):
        DimensionalSampler.sample(points, [-1])
    with pytest.raises(InvalidArgumentError):
        DimensionalSampler.sample(points, [3])
    with pytest.raises(InvalidArgumentError):
        DimensionalSampler.sample(None, [0])  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        DimensionalSampler.sample([[1.0], None], [0])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        DimensionalSampler.flatten([[1.0, 2.0], [3.0]])

    bad_rows = _encode(_writer(_int(-1), _int(1), _int(0)))
    with pytest.raises(InvalidArgumentError):
        _decode(DimensionalSampler.read_from, bad_rows)
    bad_columns = _encode(_writer(_int(1), _int(-1)))
    with pytest.raises(InvalidArgumentError):
        _decode(DimensionalSampler.read_from, bad_columns)
    with pytest.raises(InvalidArgumentError):
        _decode(DimensionalSampler.read_dimensions, bad_columns)


def test_eigenvalue_sampler_roundtrip_and_validation() -> None:
    data = [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]]
    sampled = EigenvalueSampler.sample(data, 1)
    assert len(sampled) == len(data)
    for row, expected in enumerate(data):
        assert abs(expected[0] - sampled[row][0]) <= 1e-5
        assert abs(expected[1] - sampled[row][1]) <= 1e-5

    encoded = _encode(lambda out: EigenvalueSampler.write_to(out, data, 2))
    decoded = _decode(EigenvalueSampler.read_from, encoded)
    for row, expected in enumerate(data):
        assert abs(expected[0] - decoded[row][0]) <= 1e-5
        assert abs(expected[1] - decoded[row][1]) <= 1e-5

    assert EigenvalueSampler.sample(data, 0) == [[2.0, 4.0] for _ in data]
    empty_encoded = _encode(lambda out: EigenvalueSampler.write_to(out, [], 1))
    assert _decode(EigenvalueSampler.read_from, empty_encoded) == []

    with pytest.raises(InvalidArgumentError):
        EigenvalueSampler.sample(None, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        EigenvalueSampler.sample([[]], 0)
    with pytest.raises(InvalidArgumentError):
        EigenvalueSampler.sample(data, -1)
    with pytest.raises(InvalidArgumentError):
        EigenvalueSampler.sample(data, 3)
    with pytest.raises(InvalidArgumentError):
        EigenvalueSampler.sample([[1.0, 2.0], [3.0]], 1)

    bad_header = _encode(_writer(_int(1), _int(0), _int(1)))
    with pytest.raises(InvalidArgumentError):
        _decode(EigenvalueSampler.read_from, bad_header)

    bad_mean = _encode(_writer(_int(1), _int(2), _int(1), _int(1), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(EigenvalueSampler.read_from, bad_mean)


def test_hyper_log_log_estimate_serialization_and_validation() -> None:
    sketch = HyperLogLog(12)
    for value in range(5000):
        sketch.add(value)
    estimate = sketch.estimate()
    assert 4000.0 < estimate < 6000.0
    encoded = _encode(sketch.write_to)
    decoded = _decode(HyperLogLog.read_from, encoded)
    assert abs(estimate - decoded.estimate()) <= 0.5
    assert decoded.registers == sketch.registers
    assert len(decoded.registers) == 1 << 12

    assert HyperLogLog(4).estimate() == 0.0
    small = HyperLogLog(4)
    for value in range(100):
        small.add(value)
    assert small.estimate() > 0.0

    with pytest.raises(InvalidArgumentError):
        HyperLogLog(3)
    with pytest.raises(InvalidArgumentError):
        HyperLogLog(17)
    invalid_precision = _encode(_writer(_unsigned(3, 16)))
    with pytest.raises(InvalidArgumentError):
        _decode(HyperLogLog.read_from, invalid_precision)


def test_dynamic_range_transformer_roundtrip_and_validation() -> None:
    values = [-10.0, -1.0, 0.0, 5.0, 10.0]
    encoded = _encode(lambda out: DynamicRangeTransformer.write_to(out, values, 8))
    decoded = _decode(DynamicRangeTransformer.read_from, encoded)
    assert len(decoded) == len(values)
    for index, value in enumerate(values):
        assert abs(value - decoded[index]) <= 20.0 / 255.0 + 0.01

    empty_encoded = _encode(lambda out: DynamicRangeTransformer.write_to(out, [], 8))
    assert _decode(DynamicRangeTransformer.read_from, empty_encoded) == []
    constant_encoded = _encode(lambda out: DynamicRangeTransformer.write_to(out, [3.5, 3.5], 16))
    assert _decode(DynamicRangeTransformer.read_from, constant_encoded) == [3.5, 3.5]

    with pytest.raises(InvalidArgumentError):
        DynamicRangeTransformer.write_to(ByteArrayBitOutputStream(), values, 0)
    with pytest.raises(InvalidArgumentError):
        DynamicRangeTransformer.write_to(ByteArrayBitOutputStream(), values, 33)
    with pytest.raises(InvalidArgumentError):
        DynamicRangeTransformer.write_to(ByteArrayBitOutputStream(), [1.0, math.nan], 8)
    with pytest.raises(InvalidArgumentError):
        DynamicRangeTransformer.write_to(ByteArrayBitOutputStream(), [1.0, math.inf], 8)
    with pytest.raises(InvalidArgumentError):
        DynamicRangeTransformer.write_to(ByteArrayBitOutputStream(), None, 8)  # type: ignore[arg-type]

    bad_bits = _encode(_writer(_int(0), _int(33), _double(0.0), _double(1.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(DynamicRangeTransformer.read_from, bad_bits)


def test_differential_transformer_roundtrip_and_validation() -> None:
    values = [1.5, 2.0, 10.0, 9.5, 100.0]
    deltas = DifferentialTransformer.transform(values)
    assert abs(deltas[0] - 1.5) < 1e-12
    assert abs(deltas[1] - 0.5) < 1e-12
    assert abs(deltas[3] + 0.5) < 1e-12
    assert DifferentialTransformer.inverse(deltas) == values
    encoded = _encode(lambda out: DifferentialTransformer.write_to(out, values))
    assert _decode(DifferentialTransformer.read_from, encoded) == values
    assert DifferentialTransformer.transform([]) == []
    assert DifferentialTransformer.inverse([]) == []
    with pytest.raises(InvalidArgumentError):
        DifferentialTransformer.transform(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        DifferentialTransformer.inverse(None)  # type: ignore[arg-type]


def test_exponential_range_transformer_roundtrip_and_validation() -> None:
    values = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    encoded = _encode(lambda out: ExponentialRangeTransformer.write_to(out, values, 12))
    decoded = _decode(ExponentialRangeTransformer.read_from, encoded)
    for index, value in enumerate(values):
        assert abs(decoded[index] - value) / value < 0.02
    empty_encoded = _encode(lambda out: ExponentialRangeTransformer.write_to(out, [], 8))
    assert _decode(ExponentialRangeTransformer.read_from, empty_encoded) == []

    for invalid in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(InvalidArgumentError):
            ExponentialRangeTransformer.write_to(ByteArrayBitOutputStream(), [invalid], 8)
    with pytest.raises(InvalidArgumentError):
        ExponentialRangeTransformer.write_to(ByteArrayBitOutputStream(), [1.0], 0)
    with pytest.raises(InvalidArgumentError):
        ExponentialRangeTransformer.write_to(ByteArrayBitOutputStream(), [1.0], 33)
    with pytest.raises(InvalidArgumentError):
        ExponentialRangeTransformer.write_to(ByteArrayBitOutputStream(), None, 8)  # type: ignore[arg-type]
    bad_header = _encode(_writer(_int(-1), _int(8), _double(0.0), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(ExponentialRangeTransformer.read_from, bad_header)


def test_clustering_transformer_roundtrip_and_validation() -> None:
    values = [0.0, 0.5, 1.0, 100.0, 100.5, 101.0]
    encoded = _encode(lambda out: ClusteringTransformer.write_to(out, values, 2, 10))
    decoded = _decode(ClusteringTransformer.read_from, encoded)
    assert len(decoded) == len(values)
    for value in decoded[:3]:
        assert abs(value - 0.5) <= 1.0
    for value in decoded[3:]:
        assert abs(value - 100.5) <= 1.0

    one_cluster = _encode(lambda out: ClusteringTransformer.write_to(out, [0.0, 2.0], 1, 0))
    assert _decode(ClusteringTransformer.read_from, one_cluster) == [1.0, 1.0]
    empty_encoded = _encode(lambda out: ClusteringTransformer.write_to(out, [], 4, 3))
    assert _decode(ClusteringTransformer.read_from, empty_encoded) == []
    multi = _encode(lambda out: ClusteringTransformer.write_to(out, [0.0, 1.0, 2.0, 9.0, 10.0, 11.0], 256, 2))
    assert len(_decode(ClusteringTransformer.read_from, multi)) == 6

    with pytest.raises(InvalidArgumentError):
        ClusteringTransformer.write_to(ByteArrayBitOutputStream(), values, 0, 1)
    with pytest.raises(InvalidArgumentError):
        ClusteringTransformer.write_to(ByteArrayBitOutputStream(), values, 257, 1)
    with pytest.raises(InvalidArgumentError):
        ClusteringTransformer.write_to(ByteArrayBitOutputStream(), values, 2, -1)
    with pytest.raises(InvalidArgumentError):
        ClusteringTransformer.write_to(ByteArrayBitOutputStream(), None, 2, 1)  # type: ignore[arg-type]
    bad_header = _encode(_writer(_int(1), _int(1), _int(9), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(ClusteringTransformer.read_from, bad_header)


def test_banding_transformer_roundtrip_and_validation() -> None:
    values = [0.1, 1.2, 2.4]
    encoded = _encode(lambda out: BandingTransformer.write_to(out, values, 1.0))
    decoded = _decode(BandingTransformer.read_from, encoded)
    for index, value in enumerate(values):
        assert abs(decoded[index] - value) <= 0.5
    empty_encoded = _encode(lambda out: BandingTransformer.write_to(out, [], 1.0))
    assert _decode(BandingTransformer.read_from, empty_encoded) == []
    negative = _encode(lambda out: BandingTransformer.write_to(out, [-1.0, 0.0], 0.5))
    assert len(_decode(BandingTransformer.read_from, negative)) == 2

    for invalid_width in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(InvalidArgumentError):
            BandingTransformer.write_to(ByteArrayBitOutputStream(), values, invalid_width)
    with pytest.raises(InvalidArgumentError):
        BandingTransformer.write_to(ByteArrayBitOutputStream(), None, 1.0)  # type: ignore[arg-type]
    bad_header = _encode(_writer(_int(1), _double(0.0), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(BandingTransformer.read_from, bad_header)


def test_scalar_quantizer_api_rounding_wire_and_validation() -> None:
    assert ScalarQuantizer.quantize(1.0, 0.5) == 2
    assert ScalarQuantizer.quantize(-1.0, 0.5) == -2
    assert ScalarQuantizer.quantize(-1.25, 0.5) == -2
    assert ScalarQuantizer.quantize(1.25, 0.5) == 3
    assert ScalarQuantizer.dequantize(3, 0.5) == 1.5
    quantized = ScalarQuantizer.quantize([-1.2, 0.3, 2.7], 0.5)
    assert quantized == [-2, 1, 5]
    dequantized = ScalarQuantizer.dequantize([-2, 1, 5], 0.5)
    assert dequantized == [-1.0, 0.5, 2.5]
    assert ScalarQuantizer.dequantize(b"\xfe\x03", 0.5) == [-1.0, 1.5]
    assert ScalarQuantizer.dequantize_bytes(bytearray([254, 3]), 0.5) == [-1.0, 1.5]
    assert ScalarQuantizer.dequantize_values([-2, 1], 0.5) == [-1.0, 0.5]
    assert ScalarQuantizer.quantize_values([1.0, -1.0], 1.0) == [1, -1]
    for index, value in enumerate([-1.2, 0.3, 2.7]):
        assert abs(dequantized[index] - value) <= 0.25 + 1e-9

    encoded = _encode(lambda out: ScalarQuantizer.write_to(out, [-1.2, 0.3, 2.7], 0.5))
    decoded = _decode(ScalarQuantizer.read_from, encoded)
    for index, value in enumerate([-1.2, 0.3, 2.7]):
        assert abs(decoded[index] - value) <= 0.25 + 1e-9

    wire = MockBitOutputStream()
    ScalarQuantizer.write_to(wire, [-1.0], 1.0)
    bits = wire.bit_string()
    assert len(bits) == 128
    assert bits[:32] == "0" * 31 + "1"
    assert bits[32:96] == f"{0x3FF0000000000000:064b}"
    assert bits[96:] == "1" + "0" * 30 + "1"

    with pytest.raises(InvalidArgumentError):
        ScalarQuantizer.quantize(math.nan, 1.0)
    with pytest.raises(InvalidArgumentError):
        ScalarQuantizer.quantize(math.inf, 1.0)
    with pytest.raises(InvalidArgumentError):
        ScalarQuantizer.quantize(2_147_483_648.0, 1.0)
    with pytest.raises(InvalidArgumentError):
        ScalarQuantizer.quantize([1.0], 0.0)
    for step in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(InvalidArgumentError):
            ScalarQuantizer.quantize(1.0, step)
        with pytest.raises(InvalidArgumentError):
            ScalarQuantizer.dequantize(1, step)
    with pytest.raises(InvalidArgumentError):
        ScalarQuantizer.quantize(None, 1.0)  # type: ignore[call-overload]
    with pytest.raises(InvalidArgumentError):
        ScalarQuantizer.dequantize(None, 1.0)  # type: ignore[call-overload]
    bad_header = _encode(_writer(_int(1), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(ScalarQuantizer.read_from, bad_header)


def test_vector_quantizer_roundtrip_and_validation() -> None:
    vectors = [[0.0, 0.0], [1.0, 0.0], [10.0, 10.0], [11.0, 10.0]]
    encoded = _encode(lambda out: VectorQuantizer.write_to(out, vectors, 2, 10))
    decoded = _decode(VectorQuantizer.read_from, encoded)
    assert len(decoded) == 4
    for row, original in enumerate(vectors):
        dx = decoded[row][0] - original[0]
        dy = decoded[row][1] - original[1]
        assert math.sqrt(dx * dx + dy * dy) < 2.0

    empty_encoded = _encode(lambda out: VectorQuantizer.write_to(out, [], 2, 1))
    assert _decode(VectorQuantizer.read_from, empty_encoded) == []
    assert _encode(lambda out: VectorQuantizer.write_to(out, [[1.0]], 1, 0)) != b""
    one = _encode(lambda out: VectorQuantizer.write_to(out, [[1.0, 2.0], [3.0, 4.0]], 1, 1))
    assert _decode(VectorQuantizer.read_from, one) == [[2.0, 3.0], [2.0, 3.0]]

    with pytest.raises(InvalidArgumentError):
        VectorQuantizer.write_to(ByteArrayBitOutputStream(), None, 2, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        VectorQuantizer.write_to(ByteArrayBitOutputStream(), [[]], 2, 1)
    with pytest.raises(InvalidArgumentError):
        VectorQuantizer.write_to(ByteArrayBitOutputStream(), [[1.0]], 0, 1)
    with pytest.raises(InvalidArgumentError):
        VectorQuantizer.write_to(ByteArrayBitOutputStream(), [[1.0]], 257, 1)
    with pytest.raises(InvalidArgumentError):
        VectorQuantizer.write_to(ByteArrayBitOutputStream(), [[1.0]], 1, -1)
    with pytest.raises(InvalidArgumentError):
        VectorQuantizer.write_to(ByteArrayBitOutputStream(), [[1.0, 2.0], [3.0]], 1, 0)
    bad_bits = _encode(_writer(_int(1), _int(1), _int(1), _int(9), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(VectorQuantizer.read_from, bad_bits)


def test_fractal_and_periodic_transformers() -> None:
    linear = [index * 2.0 for index in range(11)]
    encoded = _encode(lambda out: FractalTransformer.write_to(out, linear, 2))
    fractal = _decode(FractalTransformer.read_from, encoded)
    for expected, actual in zip(linear, fractal):
        assert abs(expected - actual) < 1e-9
    assert (
        _decode(
            FractalTransformer.read_from,
            _encode(lambda out: FractalTransformer.write_to(out, [], 3)),
        )
        == []
    )
    strided = _encode(lambda out: FractalTransformer.write_to(out, [1.0, 2.0, 3.0], 5))
    assert _decode(FractalTransformer.read_from, strided) == [1.0, 1.0, 1.0]
    with pytest.raises(InvalidArgumentError):
        FractalTransformer.write_to(ByteArrayBitOutputStream(), [1.0], 0)
    with pytest.raises(InvalidArgumentError):
        FractalTransformer.write_to(ByteArrayBitOutputStream(), None, 1)  # type: ignore[arg-type]
    malformed_fractal = _encode(_writer(_int(3), _int(2), _int(0)))
    with pytest.raises(InvalidArgumentError):
        _decode(FractalTransformer.read_from, malformed_fractal)

    pattern = [1.0, 2.0, 3.0]
    periodic = [pattern[index % 3] for index in range(12)]
    encoded = _encode(lambda out: PeriodicWaveTransformer.write_to(out, periodic, 3))
    reconstructed = _decode(PeriodicWaveTransformer.read_from, encoded)
    for expected, actual in zip(periodic, reconstructed):
        assert abs(expected - actual) < 1e-9
    assert (
        _decode(
            PeriodicWaveTransformer.read_from,
            _encode(lambda out: PeriodicWaveTransformer.write_to(out, [], 2)),
        )
        == []
    )
    shorter = _encode(lambda out: PeriodicWaveTransformer.write_to(out, [5.0], 3))
    assert _decode(PeriodicWaveTransformer.read_from, shorter) == [5.0]
    for invalid_period in (0, 65537):
        with pytest.raises(InvalidArgumentError):
            PeriodicWaveTransformer.write_to(ByteArrayBitOutputStream(), periodic, invalid_period)
    with pytest.raises(InvalidArgumentError):
        PeriodicWaveTransformer.write_to(ByteArrayBitOutputStream(), None, 3)  # type: ignore[arg-type]
    malformed_periodic = _encode(_writer(_int(1), _int(2), _int(1), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(PeriodicWaveTransformer.read_from, malformed_periodic)


def test_polynomial_and_regression_transformers() -> None:
    linear = [3.0 + 2.0 * index for index in range(20)]
    quadratic = [1.0 + 2.0 * index + 0.5 * index * index for index in range(20)]
    constant = [7.0] * 4

    linear_decoded = _decode(
        PolynomialEquationQuantizer.read_from,
        _encode(lambda out: PolynomialEquationQuantizer.write_to(out, linear, 1)),
    )
    for index, expected in enumerate(linear):
        assert abs(linear_decoded[index] - expected) <= 1e-6

    quadratic_decoded = _decode(
        PolynomialEquationQuantizer.read_from,
        _encode(lambda out: PolynomialEquationQuantizer.write_to(out, quadratic, 2)),
    )
    for index, expected in enumerate(quadratic):
        assert abs(quadratic_decoded[index] - expected) <= 1e-5

    constant_decoded = _decode(
        PolynomialEquationQuantizer.read_from,
        _encode(lambda out: PolynomialEquationQuantizer.write_to(out, constant, 0)),
    )
    assert constant_decoded == [7.0, 7.0, 7.0, 7.0]
    empty_poly = _decode(
        PolynomialEquationQuantizer.read_from,
        _encode(lambda out: PolynomialEquationQuantizer.write_to(out, [], 3)),
    )
    assert empty_poly == []

    regression_decoded = _decode(
        RegressionTransformer.read_from,
        _encode(lambda out: RegressionTransformer.write_to(out, linear)),
    )
    for index, expected in enumerate(linear):
        assert abs(regression_decoded[index] - expected) <= 1e-6
    assert RegressionTransformer.fit_linear([]) == [0.0, 0.0]
    assert RegressionTransformer.fit_linear([5.0]) == [5.0, 0.0]
    assert (
        _decode(
            RegressionTransformer.read_from,
            _encode(lambda out: RegressionTransformer.write_to(out, [])),
        )
        == []
    )

    with pytest.raises(InvalidArgumentError):
        PolynomialEquationQuantizer.write_to(ByteArrayBitOutputStream(), linear, -1)
    with pytest.raises(InvalidArgumentError):
        PolynomialEquationQuantizer.write_to(ByteArrayBitOutputStream(), linear, 9)
    with pytest.raises(InvalidArgumentError):
        PolynomialEquationQuantizer.write_to(ByteArrayBitOutputStream(), None, 1)  # type: ignore[arg-type]
    bad_poly = _encode(_writer(_int(1), _int(1), _int(1), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(PolynomialEquationQuantizer.read_from, bad_poly)
    with pytest.raises(InvalidArgumentError):
        RegressionTransformer.fit_linear(None)  # type: ignore[arg-type]
    bad_regression = _encode(_writer(_int(-1), _double(0.0), _double(0.0)))
    with pytest.raises(InvalidArgumentError):
        _decode(RegressionTransformer.read_from, bad_regression)


def test_bloom_filter_quantizer_roundtrip_and_validation() -> None:
    bloom = BloomFilterQuantizer(2048, 5)
    for value in range(100):
        bloom.add(value)
    for value in range(100):
        assert bloom.might_contain(value)
    false_positives = sum(1 for value in range(1000, 2000) if bloom.might_contain(value))
    assert false_positives < 50

    encoded = _encode(bloom.write_to)
    decoded = _decode(BloomFilterQuantizer.read_from, encoded)
    for value in range(100):
        assert decoded.might_contain(value)
    assert decoded.bits == bloom.bits
    assert len(decoded.bits) == (2048 + 7) // 8
    assert decoded.bit_count == 2048
    assert decoded.hash_count == 5
    assert BloomFilterQuantizer(1, 1).bits == b"\x00"

    with pytest.raises(InvalidArgumentError):
        BloomFilterQuantizer(0, 1)
    with pytest.raises(InvalidArgumentError):
        BloomFilterQuantizer(1, 0)
    bad_bits = _encode(_writer(_unsigned(0, 32), _unsigned(1, 32)))
    with pytest.raises(InvalidArgumentError):
        _decode(BloomFilterQuantizer.read_from, bad_bits)
    bad_hash = _encode(_writer(_unsigned(1, 32), _unsigned(2_147_483_648, 32)))
    with pytest.raises(InvalidArgumentError):
        _decode(BloomFilterQuantizer.read_from, bad_hash)


def test_group_wise_quantizer_int4_int3_nf4() -> None:
    values = [1.0, -2.0, 0.5, 9.5, 3.0, -0.25, 0.0, 21.0, -0.5]
    for format_value in (
        GroupWiseQuantizer.Format.INT4,
        GroupWiseQuantizer.Format.INT3,
        GroupWiseQuantizer.Format.NF4,
    ):
        quantized = GroupWiseQuantizer.quantize(values, 4, format_value, 1)
        assert quantized.value_count == len(values)
        assert quantized.group_size == 4
        assert quantized.format == format_value
        assert quantized.outlier_limit == 1
        assert quantized.group_count == 3
        assert quantized.outlier_counts == (1, 1, 1)
        assert quantized.outlier_indices[0] == 3
        assert quantized.outlier_values[0] == 9.5
        assert quantized.outlier_indices[4] == 7
        assert quantized.outlier_values[4] == 21.0
        assert quantized.outlier_indices[8] == 8
        assert quantized.outlier_values[8] == -0.5
        restored = GroupWiseQuantizer.dequantize(quantized)
        assert len(restored) == len(values)
        for group in range(quantized.group_count):
            start = group * 4
            end = min(len(values), start + 4)
            scale = quantized.scales[group]
            for entry in range(quantized.outlier_counts[group]):
                assert quantized.outlier_values[start + entry] == restored[quantized.outlier_indices[start + entry]]
            for index in range(start, end):
                is_outlier = any(
                    quantized.outlier_indices[start + entry] == index
                    for entry in range(quantized.outlier_counts[group])
                )
                if is_outlier:
                    continue
                if format_value == GroupWiseQuantizer.Format.NF4:
                    maximum = max(abs(value) for value in values[start:end])
                    assert abs(values[index] - restored[index]) <= maximum * 0.35 + 1e-5
                else:
                    assert abs(values[index] - restored[index]) <= scale * 0.5 + 1e-5

    empty = GroupWiseQuantizer.quantize([], 4, GroupWiseQuantizer.Format.INT4, 1)
    assert empty.group_count == 0
    assert GroupWiseQuantizer.dequantize(empty) == []
    zeros = GroupWiseQuantizer.quantize([0.0, 0.0, 0.0], 2, GroupWiseQuantizer.Format.INT4, 1)
    assert GroupWiseQuantizer.dequantize(zeros) == [0.0, 0.0, 0.0]
    all_outliers = GroupWiseQuantizer.quantize([1.0, -5.0], 2, GroupWiseQuantizer.Format.INT4, 5)
    assert all_outliers.outlier_counts == (2,)
    assert GroupWiseQuantizer.dequantize(all_outliers) == [1.0, -5.0]
    single = GroupWiseQuantizer.quantize([3.25], 4, GroupWiseQuantizer.Format.INT4, 0)
    assert single.group_count == 1
    assert len(GroupWiseQuantizer.dequantize(single)) == 1
    signed_codes = GroupWiseQuantizer.quantize([-7.0, 7.0], 2, GroupWiseQuantizer.Format.INT4, 0)
    assert all(-7 <= code <= 7 for code in signed_codes.codes)

    defensive = GroupWiseQuantizer.quantize([1.0, 9.0], 2, GroupWiseQuantizer.Format.INT4, 1)
    original_scale = defensive.scales[0]
    assert isinstance(defensive.scales, tuple)
    _assert_tuple_immutable(defensive.scales, 0, 99.0)
    assert defensive.scales[0] == original_scale
    with pytest.raises(FrozenInstanceError):
        setattr(defensive, "scales", ())

    with pytest.raises(InvalidArgumentError):
        GroupWiseQuantizer.quantize(None, 2, GroupWiseQuantizer.Format.INT4, 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        GroupWiseQuantizer.quantize([1.0], 0, GroupWiseQuantizer.Format.INT4, 0)
    with pytest.raises(InvalidArgumentError):
        GroupWiseQuantizer.quantize(
            [1.0],
            2,
            None,  # type: ignore[arg-type]
            0,
        )
    with pytest.raises(InvalidArgumentError):
        GroupWiseQuantizer.quantize([1.0], 2, GroupWiseQuantizer.Format.INT4, -1)
    with pytest.raises(InvalidArgumentError):
        GroupWiseQuantizer.dequantize(None)  # type: ignore[arg-type]


def test_johnson_lindenstrauss_sketch_determinism_and_validation() -> None:
    vector = [math.sin(index * 0.37) + (index % 5) * 0.1 for index in range(128)]
    first = JohnsonLindenstraussSketch.sketch(vector, 64, 2, 12345)
    second = JohnsonLindenstraussSketch.sketch(vector, 64, 2, 12345)
    different = JohnsonLindenstraussSketch.sketch(vector, 64, 2, 54321)
    assert first == second
    assert first != different
    assert len(first) == 64
    original_norm = math.sqrt(sum(value * value for value in vector))
    sketch_norm = math.sqrt(sum(value * value for value in first))
    ratio = sketch_norm / original_norm
    assert 0.5 < ratio < 2.0
    assert len(JohnsonLindenstraussSketch.sketch(vector, 32)) == 32
    assert len(JohnsonLindenstraussSketch.sketch_with_nonzeros(vector, 32, 3)) == 32
    assert JohnsonLindenstraussSketch.sketch_with_seed(vector, 16, 2, 7) == JohnsonLindenstraussSketch.sketch(
        vector, 16, 2, 7
    )
    assert JohnsonLindenstraussSketch.sketch([0.0, -0.0], 8) == [0.0] * 8

    floats = [float(value) for value in vector]
    float_sketch = JohnsonLindenstraussSketch.sketch_f32_with_seed(floats, 16, 3, 7)
    assert len(float_sketch) == 16
    assert float_sketch == JohnsonLindenstraussSketch.sketch_f32_with_seed(floats, 16, 3, 7)
    assert len(JohnsonLindenstraussSketch.sketch_f32(floats, 8)) == 8
    assert JohnsonLindenstraussSketch.sketch_f32_with_nonzeros(floats, 8, 2) == JohnsonLindenstraussSketch.sketch_f32(
        floats, 8, 2
    )

    with pytest.raises(InvalidArgumentError):
        JohnsonLindenstraussSketch.sketch(None, 8)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        JohnsonLindenstraussSketch.sketch(vector, 0)
    with pytest.raises(InvalidArgumentError):
        JohnsonLindenstraussSketch.sketch_with_nonzeros(vector, 8, 0)
    with pytest.raises(InvalidArgumentError):
        JohnsonLindenstraussSketch.sketch_f32(None, 8)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        JohnsonLindenstraussSketch.sketch_f32(floats, 0)
    with pytest.raises(InvalidArgumentError):
        JohnsonLindenstraussSketch.sketch_f32_with_nonzeros(floats, 8, 0)


def test_orthogonal_block_float_codec_error_bound_and_validation() -> None:
    values = [math.sin(index * 0.21) * 7.0 + math.cos(index * 0.07) * 2.0 for index in range(100)]
    epsilon = 0.05
    for block_size in (1, 4, 8, 16, 32):
        hint = OrthogonalBlockFloatCodec.Hint(block_size, epsilon)
        result = OrthogonalBlockFloatCodec.compress(values, hint)
        assert result.value_count == len(values)
        assert result.block_size == block_size
        assert result.max_absolute_error == epsilon
        assert result.block_count == (len(values) + block_size - 1) // block_size
        assert result.step_size == hint.step_size
        restored = OrthogonalBlockFloatCodec.decompress(result)
        assert len(restored) == len(values)
        max_error = max(abs(value - restored[index]) for index, value in enumerate(values))
        assert max_error <= epsilon + 1e-4

    hint = OrthogonalBlockFloatCodec.Hint(8, 0.1)
    empty = OrthogonalBlockFloatCodec.compress([], hint)
    assert OrthogonalBlockFloatCodec.decompress(empty) == []
    padded = OrthogonalBlockFloatCodec.compress([1.0, 2.0, 3.0], OrthogonalBlockFloatCodec.Hint(4, 0.1))
    assert padded.block_count == 1
    assert len(OrthogonalBlockFloatCodec.decompress(padded)) == 3
    coefficients = padded.coefficients
    original_coefficient = coefficients[0]
    assert isinstance(coefficients, tuple)
    _assert_tuple_immutable(coefficients, 0, 123456)
    assert padded.coefficients[0] == original_coefficient

    assert OrthogonalBlockFloatCodec.Hint(4, 0.1).step_size == pytest.approx(0.1)
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.Hint(0, 0.1)
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.Hint(4, 0.0)
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.Hint(4, math.nan)
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.Hint(4, math.inf)
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.compress([math.nan], hint)
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.compress(None, hint)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.compress([1.0], None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        OrthogonalBlockFloatCodec.decompress(None)  # type: ignore[arg-type]


def test_tensor_train_packing_contraction_and_validation() -> None:
    first = TensorTrainPacking.Core(1, 2, 2, [1.0, 2.0, 3.0, 4.0])
    second = TensorTrainPacking.Core(2, 2, 1, [5.0, 6.0, 7.0, 8.0])
    cores = [first, second]
    assert first.left_rank == 1
    assert first.physical_size == 2
    assert first.right_rank == 2
    assert first.value(0, 1, 1) == 4.0
    assert TensorTrainPacking.contract(cores) == [19.0, 22.0, 43.0, 50.0]
    assert TensorTrainPacking.contract_at(cores, [0, 0]) == 19.0
    assert TensorTrainPacking.contract_at(cores, [0, 1]) == 22.0
    assert TensorTrainPacking.contract_at(cores, [1, 0]) == 43.0
    assert TensorTrainPacking.contract_at(cores, [1, 1]) == 50.0

    encoded = _encode(lambda out: TensorTrainPacking.pack(out, cores))
    restored = _decode(TensorTrainPacking.unpack, encoded)
    assert len(restored) == 2
    assert TensorTrainPacking.contract(restored) == [19.0, 22.0, 43.0, 50.0]
    assert TensorTrainPacking.contract([]) == []

    first_values = first.values
    assert first_values == (1.0, 2.0, 3.0, 4.0)
    _assert_tuple_immutable(first_values, 0, 9.0)
    with pytest.raises(FrozenInstanceError):
        setattr(first, "left_rank", 2)

    middle = TensorTrainPacking.Core(2, 2, 2, [1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 4.0])
    last = TensorTrainPacking.Core(2, 2, 1, [1.0, 2.0, 3.0, 4.0])
    three_cores = [first, middle, last]
    dense = TensorTrainPacking.contract(three_cores)
    assert dense == [19.0, 26.0, 26.0, 36.0, 39.0, 54.0, 54.0, 76.0]
    for x in range(2):
        for y in range(2):
            for z in range(2):
                assert dense[x * 4 + y * 2 + z] == TensorTrainPacking.contract_at(three_cores, [x, y, z])

    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.Core(0, 2, 1, [])
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.Core(1, 2, 1, [1.0])
    with pytest.raises(IndexOutOfBoundsError):
        first.value(-1, 0, 0)
    with pytest.raises(IndexOutOfBoundsError):
        first.value(0, 2, 0)
    with pytest.raises(IndexOutOfBoundsError):
        first.value(0, 0, 2)
    with pytest.raises(IndexOutOfBoundsError):
        TensorTrainPacking.contract_at(three_cores, [-1, 0, 0])
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract_at(three_cores, [0, 0])
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract_at(None, [0, 0])  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract_at(three_cores, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.pack(None, cores)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.pack(ByteArrayBitOutputStream(), None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.pack(
            ByteArrayBitOutputStream(),
            [None],  # type: ignore[list-item]
        )
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.unpack(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract([first])
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract([TensorTrainPacking.Core(2, 2, 1, [1.0, 2.0, 3.0, 4.0])])
    with pytest.raises(InvalidArgumentError):
        TensorTrainPacking.contract(
            [
                TensorTrainPacking.Core(1, 2, 2, [1.0, 2.0, 3.0, 4.0]),
                TensorTrainPacking.Core(1, 2, 1, [1.0, 2.0]),
            ]
        )
    negative_count = _encode(_writer(_int(-1)))
    with pytest.raises(InvalidArgumentError):
        _decode(TensorTrainPacking.unpack, negative_count)
    invalid_dims = _encode(_writer(_int(1), _int(0), _int(1), _int(1)))
    with pytest.raises(InvalidArgumentError):
        _decode(TensorTrainPacking.unpack, invalid_dims)


def test_kv_cache_delta_and_outliers() -> None:
    values = [1.0, 2.0, 1.1, 2.1, 50.0, 2.2, 1.2, 2.3]
    hint = KvCacheDeltaCodec.Hint(2, 1)
    result = KvCacheDeltaCodec.encode(values, hint)
    assert result.sequence_length == 4
    assert result.channels == 2
    assert result.outlier_limit == hint.outlier_limit
    restored = KvCacheDeltaCodec.decode(result)
    assert restored[4] == 50.0
    assert restored[0] == 1.0
    assert abs(restored[2] - 1.1) <= 0.5
    assert abs(restored[7] - 2.3) <= 0.5
    assert len(result.outlier_indices) == 4
    assert result.outlier_counts[2] == 1
    assert result.outlier_indices[2] == 4
    assert result.outlier_values[2] == 50.0

    empty = KvCacheDeltaCodec.encode([], KvCacheDeltaCodec.Hint(2, 1))
    assert empty.sequence_length == 0
    assert KvCacheDeltaCodec.decode(empty) == []
    assert len(empty.codes) == 0
    assert len(empty.outlier_indices) == 0
    assert KvCacheDeltaCodec.encode([1.0], KvCacheDeltaCodec.Hint(1, 0)).channel_scales[0] == pytest.approx(
        1.0 / 7.0, abs=1e-7
    )

    original_scale = result.channel_scales[0]
    assert isinstance(result.channel_scales, tuple)
    _assert_tuple_immutable(result.channel_scales, 0, 99.0)
    assert result.channel_scales[0] == original_scale
    with pytest.raises(FrozenInstanceError):
        setattr(result, "channels", 3)

    with pytest.raises(InvalidArgumentError):
        KvCacheDeltaCodec.encode(None, hint)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        KvCacheDeltaCodec.encode(values, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        KvCacheDeltaCodec.encode([0.0, 0.0, 0.0], hint)
    with pytest.raises(InvalidArgumentError):
        KvCacheDeltaCodec.Hint(0, 0)
    with pytest.raises(InvalidArgumentError):
        KvCacheDeltaCodec.Hint(2, -1)
    with pytest.raises(InvalidArgumentError):
        KvCacheDeltaCodec.decode(None)  # type: ignore[arg-type]


def test_matryoshka_prefixes_and_progressive_layers() -> None:
    vector = [math.sin(index * 0.11) * 10.0 for index in range(256)]
    dimensions = [64, 128, 256]
    all_layers = MatryoshkaVectorQuantizer.quantize(vector, dimensions, ProgressiveHint(256))
    assert len(all_layers) == 3
    assert len(all_layers[0]) == 64
    assert len(all_layers[1]) == 128
    assert len(all_layers[2]) == 256

    first_two = MatryoshkaVectorQuantizer.quantize(vector, dimensions, ProgressiveHint(256, 100, 1))
    assert len(first_two) == 2
    assert len(first_two[1]) == 128
    first_only = MatryoshkaVectorQuantizer.quantize(vector, dimensions, ProgressiveHint.with_limits(256, None, 0))
    assert len(first_only) == 1
    assert len(first_only[0]) == 64
    none_quality = MatryoshkaVectorQuantizer.quantize(vector, dimensions, ProgressiveHint.with_limits(0, None, 0))
    assert len(none_quality) == 1

    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(None, dimensions, ProgressiveHint(1))  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(vector, None, ProgressiveHint(1))  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(vector, [], ProgressiveHint(1))
    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(vector, [64, 64], ProgressiveHint(1))
    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(vector, [300], ProgressiveHint(1))
    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(vector, [0], ProgressiveHint(1))
    with pytest.raises(InvalidArgumentError):
        MatryoshkaVectorQuantizer.quantize(vector, dimensions, None)  # type: ignore[arg-type]


def test_top_k_sparse_delta_and_feedback_residual() -> None:
    gradient = [0.1, -7.0, 0.2, 3.0, -0.05]
    result = TopKSparseDeltaCodec.encode(gradient, 2)
    assert result.length == len(gradient)
    assert len(result.indices) == 2
    assert len(result.values) == 2
    assert result.indices == (1, 3)
    dense = TopKSparseDeltaCodec.decode(result)
    assert dense[1] == -7.0
    assert dense[3] == 3.0
    for index, value in enumerate(gradient):
        assert abs(value - (dense[index] + result.residual[index])) <= 1e-6

    zeros = TopKSparseDeltaCodec.encode([0.0, 0.0, 0.0], 2)
    assert TopKSparseDeltaCodec.decode(zeros)[0] == 0.0
    assert TopKSparseDeltaCodec.encode([0.0, 0.0, 0.0], 0).residual[0] == 0.0
    assert TopKSparseDeltaCodec.encode(gradient, len(gradient)).indices == (
        1,
        3,
        2,
        0,
        4,
    )
    assert isinstance(result.residual, tuple)
    _assert_tuple_immutable(result.residual, 0, 1.0)

    with pytest.raises(InvalidArgumentError):
        TopKSparseDeltaCodec.encode(None, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TopKSparseDeltaCodec.encode(gradient, -1)
    with pytest.raises(InvalidArgumentError):
        TopKSparseDeltaCodec.encode(gradient, len(gradient) + 1)
    with pytest.raises(InvalidArgumentError):
        TopKSparseDeltaCodec.decode(None)  # type: ignore[arg-type]
