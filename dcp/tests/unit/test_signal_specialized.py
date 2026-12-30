"""Tests for signal transforms and specialized DCP entities."""

from __future__ import annotations

import math
import random
import struct
from typing import Any, cast

import pytest

from dcp.entities.bit import Bit
from dcp.entities.signal import (
    DiscreteCosineTransform,
    DiscreteWaveletTransform,
    FastFourierTransform,
    HadamardTransform,
    ModifiedDiscreteCosineTransform,
    dct_forward,
    dct_forward_2d,
    dct_inverse,
    dct_inverse_2d,
    fft_forward,
    fft_inverse,
    haar_forward,
    haar_forward_int,
    haar_inverse,
    haar_inverse_int,
    hadamard_forward,
    hadamard_inverse,
    lift53_forward,
    lift53_forward_int,
    lift53_inverse,
    lift53_inverse_int,
    lift97_forward,
    lift97_inverse,
    mdct_forward,
    mdct_forward_fast,
    mdct_inverse,
    mdct_inverse_fast,
    sine_window,
)
from dcp.entities.specialized import (
    BackgroundValueFinder,
    Chunk,
    ColorFormatConvertor,
    ContentDefinedChunker,
    Event,
    EventCameraQuadtree,
    IntraPredictor,
    KeyframeDecimator,
    LoopFilter,
    MotionPredictor,
    PerceptualWeights,
    PredictiveFilter,
    Quadtree,
    RollingHash,
    ShapeBinner,
    SymplecticIntegrator,
    WaveGenerator,
    XorRollbackDelta,
    bin_values,
    chunk,
    count_background,
    deblock,
    delta_of_delta,
    find_background_value,
    find_best_translation,
    find_foreground_indices,
    generate_sine,
    generate_square,
    generate_triangle,
    inverse_delta_of_delta,
    paeth,
    partition,
    read_delta_of_delta,
    read_xor_doubles,
    reconstruct_keyframes,
    rgb_to_grayscale,
    rgb_to_ycbcr,
    select_keyframes,
    simulate,
    write_delta_of_delta,
    write_xor_doubles,
    xor_delta,
    ycbcr_to_rgb,
)
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream
from dcp.util import (
    read_unsigned_long,
    to_signed_64,
    to_unsigned_64,
    write_unsigned_long,
    zigzag_encode,
)


def _none() -> Any:
    return None


def _assert_close(expected: list[float], actual: list[float], tolerance: float) -> None:
    assert len(expected) == len(actual)
    for expected_value, actual_value in zip(expected, actual):
        assert actual_value == pytest.approx(expected_value, abs=tolerance)


def test_signal_package_module_aliases_are_importable() -> None:
    assert DiscreteCosineTransform.forward is dct_forward
    assert DiscreteCosineTransform.inverse is dct_inverse
    assert DiscreteCosineTransform.forward_2d is dct_forward_2d
    assert DiscreteCosineTransform.inverse_2d is dct_inverse_2d
    assert FastFourierTransform.forward is fft_forward
    assert FastFourierTransform.inverse is fft_inverse
    assert HadamardTransform.forward is hadamard_forward
    assert HadamardTransform.inverse is hadamard_inverse
    assert DiscreteWaveletTransform.haar_forward is haar_forward
    assert ModifiedDiscreteCosineTransform.forward is mdct_forward
    assert ModifiedDiscreteCosineTransform.sine_window is sine_window


def test_dct_forward_inverse_flat_and_random_signal() -> None:
    flat = [2.0, 2.0, 2.0, 2.0]
    spectrum = dct_forward(flat)
    assert spectrum[0] == pytest.approx(4.0, abs=1e-9)
    for value in spectrum[1:]:
        assert value == pytest.approx(0.0, abs=1e-9)
    restored = dct_inverse(spectrum)
    _assert_close(flat, restored, 1e-9)

    signal = [math.sin(index * 0.3) + 0.1 * index for index in range(16)]
    transformed = dct_forward(signal)
    reconstructed = dct_inverse(transformed)
    _assert_close(signal, reconstructed, 1e-9)

    assert dct_forward([]) == []
    assert dct_inverse([]) == []


def test_dct_two_dimensional_roundtrip_and_validation() -> None:
    block = [float(index % 17 - 8) for index in range(64)]
    coefficients = dct_forward_2d(block, 8)
    restored = dct_inverse_2d(coefficients, 8)
    _assert_close(block, restored, 1e-9)

    with pytest.raises(InvalidArgumentError):
        dct_forward(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        dct_inverse(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        dct_forward_2d([1.0, 2.0], 2)
    with pytest.raises(InvalidArgumentError):
        dct_forward_2d(cast(Any, _none()), 2)
    with pytest.raises(InvalidArgumentError):
        dct_inverse_2d([1.0] * 4, 0)


def test_discrete_wavelet_double_roundtrips_and_known_haar() -> None:
    signals: list[list[float]] = [
        [0.0, 0.0],
        [1.0, -2.0, 3.5, 0.25, -1.5, 4.0, 2.0, -0.75],
        [math.sin(index * 0.21) + 0.1 * index for index in range(64)],
        [float(index % 5 - 2) for index in range(18)],
    ]
    for signal in signals:
        _assert_close(signal, haar_inverse(haar_forward(signal)), 1e-12)
        _assert_close(signal, lift53_inverse(lift53_forward(signal)), 1e-10)
        _assert_close(signal, lift97_inverse(lift97_forward(signal)), 1e-9)

    assert haar_forward([1.0, 2.0]) == pytest.approx([1.5, 1.0], abs=1e-12)
    with pytest.raises(InvalidArgumentError):
        haar_forward([1.0, 2.0, 3.0])
    with pytest.raises(InvalidArgumentError):
        lift53_forward([1.0, 2.0, 3.0])
    with pytest.raises(InvalidArgumentError):
        lift97_forward([1.0, 2.0, 3.0])
    with pytest.raises(InvalidArgumentError):
        haar_inverse(cast(Any, _none()))


def test_discrete_wavelet_integer_roundtrips_and_wrapping() -> None:
    values = [1, -2, 3, 7, -5, 0, 12, -8]
    assert haar_inverse_int(haar_forward_int(values)) == values
    assert lift53_inverse_int(lift53_forward_int(values)) == values
    boundary = [2147483647, -2147483648, 123456789, -987654321, 0, 1, -1, 42]
    assert haar_inverse_int(haar_forward_int(boundary)) == boundary
    assert lift53_inverse_int(lift53_forward_int(boundary)) == boundary
    with pytest.raises(InvalidArgumentError):
        haar_forward_int([1, 2, 3])
    with pytest.raises(InvalidArgumentError):
        lift53_forward_int([1, 2, 3])


def test_fast_fourier_transform_impulse_roundtrip_and_precision() -> None:
    real = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    imaginary = [0.0] * 8
    fft_forward(real, imaginary)
    for index in range(8):
        assert real[index] == pytest.approx(1.0, abs=1e-9)
        assert imaginary[index] == pytest.approx(0.0, abs=1e-9)
    fft_inverse(real, imaginary)
    assert real[0] == pytest.approx(1.0, abs=1e-9)
    assert real[1] == pytest.approx(0.0, abs=1e-9)
    assert real[7] == pytest.approx(0.0, abs=1e-9)
    assert imaginary[0] == pytest.approx(0.0, abs=1e-9)

    samples_real = [0.25, -0.5, 1.0, 0.75, -0.25, 0.5, 0.0, -1.0]
    samples_imaginary = [0.0] * 8
    original = list(samples_real)
    fft_forward(samples_real, samples_imaginary)
    fft_inverse(samples_real, samples_imaginary)
    for index in range(len(original)):
        assert samples_real[index] == pytest.approx(original[index], abs=1e-9)
        assert samples_imaginary[index] == pytest.approx(0.0, abs=1e-9)


def test_fast_fourier_transform_large_precision_and_rejection() -> None:
    length = 2048
    real = [math.sin(0.017 * index) + 0.25 * math.cos(0.31 * index) for index in range(length)]
    imaginary = [0.0] * length
    original = list(real)
    fft_forward(real, imaginary)
    fft_inverse(real, imaginary)
    for index in range(length):
        assert real[index] == pytest.approx(original[index], abs=1e-9)
        assert imaginary[index] == pytest.approx(0.0, abs=1e-9)

    empty_real: list[float] = []
    empty_imaginary: list[float] = []
    fft_forward(empty_real, empty_imaginary)
    assert empty_real == []
    assert empty_imaginary == []

    with pytest.raises(InvalidArgumentError):
        fft_forward([0.0] * 3, [0.0] * 3)
    with pytest.raises(InvalidArgumentError):
        fft_forward([0.0] * 4, [0.0] * 3)
    with pytest.raises(InvalidArgumentError):
        fft_forward(cast(Any, _none()), [0.0])
    with pytest.raises(InvalidArgumentError):
        fft_inverse([0.0], cast(Any, _none()))


def test_hadamard_roundtrip_and_validation() -> None:
    input_samples = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5, 2.0, 0.0]
    transformed = hadamard_forward(input_samples)
    restored = hadamard_inverse(transformed)
    _assert_close(input_samples, restored, 1e-9)
    assert hadamard_forward([1.0, 0.0, 0.0, 0.0]) == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-12)
    assert hadamard_forward([]) == []
    with pytest.raises(InvalidArgumentError):
        hadamard_forward([0.0] * 3)
    with pytest.raises(InvalidArgumentError):
        hadamard_inverse(cast(Any, _none()))


def test_mdct_overlap_add_reconstruction_and_validation() -> None:
    block = 16
    frame_length = block * 2
    signal_length = block * 6
    signal = [math.sin(index * 0.17) + 0.5 * math.cos(index * 0.071) for index in range(signal_length)]
    window = sine_window(frame_length)
    reconstructed = [0.0] * (signal_length + frame_length)
    for start in range(0, signal_length - frame_length + 1, block):
        frame = [signal[start + index] * window[index] for index in range(frame_length)]
        spectrum = mdct_forward(frame)
        inverse = mdct_inverse(spectrum)
        for index in range(frame_length):
            reconstructed[start + index] += inverse[index] * window[index]
    for index in range(block * 2, signal_length - block * 2):
        assert signal[index] == pytest.approx(reconstructed[index], abs=1e-9)

    assert len(mdct_forward([1.0, 2.0, 3.0, 4.0])) == 2
    with pytest.raises(InvalidArgumentError):
        mdct_forward([1.0, 2.0, 3.0])
    with pytest.raises(InvalidArgumentError):
        mdct_forward([])
    with pytest.raises(InvalidArgumentError):
        mdct_inverse([])
    with pytest.raises(InvalidArgumentError):
        sine_window(0)
    with pytest.raises(InvalidArgumentError):
        mdct_forward(cast(Any, _none()))


def test_mdct_fast_matches_direct_for_power_and_non_power_sizes() -> None:
    frame = [math.sin(index * 0.19) + 0.3 * math.cos(index * 0.07) for index in range(32)]
    direct = mdct_forward(frame)
    fast = mdct_forward_fast(frame)
    _assert_close(direct, fast, 1e-8)
    direct_inverse = mdct_inverse(direct)
    fast_inverse = mdct_inverse_fast(fast)
    _assert_close(direct_inverse, fast_inverse, 1e-8)

    non_power_frame = [float(index) for index in range(12)]
    non_power_direct = mdct_forward(non_power_frame)
    non_power_fast = mdct_forward_fast(non_power_frame)
    _assert_close(non_power_direct, non_power_fast, 1e-9)

    assert sine_window(4) == pytest.approx([math.sin((math.pi / 4) * (index + 0.5)) for index in range(4)], abs=1e-12)


def test_background_value_finder() -> None:
    frame = bytearray(100)
    frame[10] = 1
    frame[20] = 2
    frame[30] = 2
    data = bytes(frame)
    assert find_background_value(data) == 0
    assert BackgroundValueFinder.find_background_value(data) == 0
    assert count_background(data, 0) == 97
    assert BackgroundValueFinder.count_background(data, 0) == 97
    assert find_foreground_indices(data, 0) == [10, 20, 30]
    assert BackgroundValueFinder.find_foreground_indices(data, 0) == [10, 20, 30]

    assert find_background_value(bytes([7, 7, 9, 9, 9])) == 9
    assert find_background_value(bytes([5, 5, 5, 9, 9, 9])) == 5
    assert find_background_value(bytes([255])) == 255
    assert count_background(bytes([255, 0]), -1) == 1
    assert find_foreground_indices(b"", 0) == []
    with pytest.raises(InvalidArgumentError):
        find_background_value(b"")
    with pytest.raises(InvalidArgumentError):
        find_background_value(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        count_background(cast(Any, _none()), 0)
    with pytest.raises(InvalidArgumentError):
        find_foreground_indices(cast(Any, _none()), 0)


def test_color_format_convertor() -> None:
    rgb = bytes(
        [
            255,
            0,
            0,
            0,
            255,
            0,
            0,
            0,
            255,
            255,
            255,
            255,
            0,
            0,
            0,
            123,
            45,
            200,
        ]
    )
    ycbcr = rgb_to_ycbcr(rgb)
    round_tripped = ycbcr_to_rgb(ycbcr)
    for original, restored in zip(rgb, round_tripped):
        assert abs(original - restored) <= 3
    gray = rgb_to_grayscale(rgb)
    assert gray == bytes([76, 150, 29, 255, 0, 86])
    assert ColorFormatConvertor.rgb_to_ycbcr(rgb) == ycbcr
    assert ColorFormatConvertor.ycbcr_to_rgb(ycbcr) == round_tripped
    assert ColorFormatConvertor.rgb_to_grayscale(rgb) == gray
    assert rgb_to_ycbcr(b"") == b""
    assert ycbcr_to_rgb(b"") == b""

    with pytest.raises(InvalidArgumentError):
        rgb_to_ycbcr(b"\x01\x02")
    with pytest.raises(InvalidArgumentError):
        ycbcr_to_rgb(b"\x01\x02")
    with pytest.raises(InvalidArgumentError):
        rgb_to_grayscale(b"\x01\x02")
    with pytest.raises(InvalidArgumentError):
        rgb_to_ycbcr(cast(Any, _none()))


def test_rolling_hash_append_slide_reset_and_validation() -> None:
    data = random.Random(11).randbytes(5000)
    rolling = RollingHash(4, 257)
    for index in range(4):
        rolling.append(data[index])
    reference = RollingHash(4, 257)
    for index in range(1, 4):
        reference.append(data[index])
    reference.append(data[4])
    rolling.slide(data[0], data[4])
    assert rolling.window_size == 4
    assert rolling.value == reference.value
    assert rolling.value == to_signed_64(data[1] * 257**3 + data[2] * 257**2 + data[3] * 257 + data[4])
    rolling.reset()
    assert rolling.value == 0

    with pytest.raises(InvalidArgumentError):
        RollingHash(0, 257)
    with pytest.raises(InvalidArgumentError):
        RollingHash(4, 1)
    with pytest.raises(InvalidArgumentError):
        RollingHash(4, 0)


def test_content_defined_chunking_and_rolling_hash_parity() -> None:
    data = random.Random(11).randbytes(5000)
    chunks = ContentDefinedChunker.chunk(data, 64, 512, 128, 257)
    assert len(chunks) > 5
    position = 0
    for chunk_definition in chunks:
        assert chunk_definition.offset == position
        assert 64 <= chunk_definition.length <= 512
        position += chunk_definition.length
    assert position == len(data)
    duplicate = chunk(data, 64, 512, 128, 257)
    assert duplicate == chunks
    assert chunk(b"", 64, 512, 128, 1) == []
    assert chunk(b"abc", 1, 2, 1, 2) == [Chunk(0, 1), Chunk(1, 1), Chunk(2, 1)]

    with pytest.raises(InvalidArgumentError):
        chunk(cast(Any, _none()), 64, 512, 128, 257)
    with pytest.raises(InvalidArgumentError):
        chunk(data, 0, 512, 128, 257)
    with pytest.raises(InvalidArgumentError):
        chunk(data, 64, 32, 128, 257)
    with pytest.raises(InvalidArgumentError):
        chunk(data, 64, 512, 0, 257)
    with pytest.raises(InvalidArgumentError):
        chunk(data, 64, 512, 100, 257)
    with pytest.raises(InvalidArgumentError):
        chunk(data, 64, 512, 128, 1)


def test_event_camera_quadtree_grouping_and_validation() -> None:
    events = [
        Event(7, 7, 100, True),
        Event(1, 2, 50, False),
        Event(2, 3, 75, True),
        Event(7, 6, 40, False),
    ]
    result = EventCameraQuadtree.encode(events, 8, 8, 2, 4)
    assert result.width == 8
    assert result.height == 8
    assert result.minimum_block_size == 2
    assert result.maximum_block_size == 4
    assert result.event_count == len(events)
    assert result.block_count > 0
    assert isinstance(result.block_x, tuple)
    assert EventCameraQuadtree.Result is type(result)

    decoded = EventCameraQuadtree.decode(result)
    assert len(decoded) == len(events)
    for event in events:
        assert event in decoded

    block = 0
    read = 0
    while block < result.block_count:
        count = result.block_event_counts[block]
        timestamp = 0
        for _ in range(count):
            timestamp += result.timestamp_deltas[read]
            assert timestamp == decoded[read].timestamp
            read += 1
        block += 1

    empty = EventCameraQuadtree.encode([], 8, 8, 2, 4)
    assert empty.event_count == 0
    assert EventCameraQuadtree.decode(empty) == []
    assert empty.block_count == 4
    populated_blocks = [i for i, count in enumerate(result.block_event_counts) if count > 0]
    assert populated_blocks
    first_block = populated_blocks[0]
    assert result.block_first_timestamp[first_block] >= 0

    with pytest.raises(InvalidArgumentError):
        EventCameraQuadtree.encode(cast(Any, _none()), 8, 8, 2, 4)
    with pytest.raises(InvalidArgumentError):
        EventCameraQuadtree.encode([Event(9, 0, 1, True)], 8, 8, 2, 4)
    with pytest.raises(InvalidArgumentError):
        EventCameraQuadtree.encode([cast(Any, _none())], 8, 8, 2, 4)
    with pytest.raises(InvalidArgumentError):
        EventCameraQuadtree.encode([], 8, 8, 3, 6)
    with pytest.raises(InvalidArgumentError):
        EventCameraQuadtree.decode(cast(Any, _none()))


def test_quadtree_partition_and_validation() -> None:
    blocks = Quadtree.partition(16, 16, 4, 16, lambda block: True)
    assert len(blocks) == 16
    assert blocks[0].size == 4
    assert blocks[0] == Quadtree.Block(0, 0, 4)
    unsplit = partition(16, 16, 4, 16, lambda block: False)
    assert len(unsplit) == 1
    assert unsplit[0].size == 16
    assert blocks[0] != partition(16, 16, 4, 16, lambda block: False)[0]

    with pytest.raises(InvalidArgumentError):
        partition(0, 16, 4, 16, lambda block: True)
    with pytest.raises(InvalidArgumentError):
        partition(16, 0, 4, 16, lambda block: True)
    with pytest.raises(InvalidArgumentError):
        partition(16, 16, 0, 16, lambda block: True)
    with pytest.raises(InvalidArgumentError):
        partition(16, 16, 8, 4, lambda block: True)
    with pytest.raises(InvalidArgumentError):
        partition(16, 16, 3, 6, lambda block: True)
    with pytest.raises(InvalidArgumentError):
        partition(10, 16, 2, 4, lambda block: True)
    with pytest.raises(InvalidArgumentError):
        partition(16, 16, 4, 16, cast(Any, _none()))


def test_intra_predictor_modes_and_validation() -> None:
    frame = [x * 20 + y * 5 for y in range(8) for x in range(8)]
    prediction = IntraPredictor.predict(frame, 8, 8, 4, 4, 4, IntraPredictor.PLANAR, 128)
    assert len(prediction) == 16
    assert prediction[0] == 87
    assert IntraPredictor.DC == 0
    assert IntraPredictor.PLANAR == 1
    assert IntraPredictor.VERTICAL == 2
    assert IntraPredictor.HORIZONTAL == 3
    assert IntraPredictor.MODE_COUNT == 4
    assert IntraPredictor.Mode.PLANAR is not None

    top_only = IntraPredictor.predict(frame, 8, 8, 0, 4, 2, IntraPredictor.VERTICAL, 128)
    assert top_only == [frame[3 * 8 + 0], frame[3 * 8 + 1]] * 2
    left_only = IntraPredictor.predict(frame, 8, 8, 4, 0, 2, IntraPredictor.HORIZONTAL, 128)
    assert left_only == [frame[0 * 8 + 3], frame[0 * 8 + 3], frame[1 * 8 + 3], frame[1 * 8 + 3]]
    no_neighbors = IntraPredictor.predict(frame, 8, 8, 0, 0, 2, IntraPredictor.DC, 128)
    assert no_neighbors == [128] * 4
    no_neighbors_planar = IntraPredictor.predict([0] * 4, 2, 2, 0, 0, 2, IntraPredictor.PLANAR, 77)
    assert no_neighbors_planar == [77] * 4
    dc_with_neighbors = IntraPredictor.predict([100] * 4, 2, 2, 0, 0, 2, IntraPredictor.DC, 0)
    assert dc_with_neighbors == [0] * 4
    clamp_frame = [300, -5, 260, 200]
    clamped = IntraPredictor.predict(clamp_frame, 2, 2, 1, 1, 1, IntraPredictor.PLANAR, 0)
    assert clamped == [max(0, min(255, (clamp_frame[1] + clamp_frame[2]) // 2))]

    with pytest.raises(InvalidArgumentError):
        IntraPredictor.predict(cast(Any, _none()), 8, 8, 0, 0, 4, IntraPredictor.DC, 0)
    with pytest.raises(InvalidArgumentError):
        IntraPredictor.predict([0] * 4, 2, 2, 1, 0, 2, IntraPredictor.DC, 0)
    with pytest.raises(InvalidArgumentError):
        IntraPredictor.predict([0] * 4, 2, 2, 0, 0, 0, IntraPredictor.DC, 0)
    with pytest.raises(InvalidArgumentError):
        IntraPredictor.predict([0] * 4, 2, 2, 0, 0, 2, 4, 0)
    with pytest.raises(InvalidArgumentError):
        IntraPredictor.predict([0] * 4, 2, 2, 0, 0, 2, -1, 0)


def test_keyframe_decimator_selection_reconstruction_and_validation() -> None:
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    linear = [[float(value)] for value in range(6)]
    linear_keys = select_keyframes(times, linear, 0.0)
    assert linear_keys == [0, 5]
    linear_restored = reconstruct_keyframes(times, linear, linear_keys)
    for expected, restored in zip(linear, linear_restored):
        assert restored[0] == pytest.approx(expected[0], abs=1e-12)

    curved = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 10.0], [4.0, 4.0], [5.0, 5.0]]
    curved_keys = KeyframeDecimator.select_keyframes(times, curved, 0.5)
    assert len(curved_keys) >= 2
    assert curved_keys[0] == 0
    assert curved_keys[-1] == 5
    restored_rows = KeyframeDecimator.reconstruct(times, curved, curved_keys)
    for expected_row, restored_row in zip(curved, restored_rows):
        squared = sum((expected_row[dimension] - restored_row[dimension]) ** 2 for dimension in range(2))
        assert math.sqrt(squared) <= 0.5 + 1e-9

    assert KeyframeDecimator.select_keyframes([], [], 0.1) == []
    single = KeyframeDecimator.select_keyframes([0.0], [[1.0, 2.0]], 0.1)
    assert single == [0]
    assert KeyframeDecimator.reconstruct([0.0], [[1.0, 2.0]], single) == [[1.0, 2.0]]

    with pytest.raises(InvalidArgumentError):
        select_keyframes(cast(Any, _none()), [], 0.1)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([], cast(Any, _none()), 0.1)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([0.0, 1.0], [], 0.1)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([0.0, 1.0], [[1.0], [2.0]], -0.1)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([0.0, 1.0], [[1.0], [2.0]], math.nan)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([0.0, 1.0], [[1.0], [2.0]], math.inf)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([1.0, 0.0], [[1.0], [2.0]], 0.1)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([0.0], cast(Any, [None]), 0.1)
    with pytest.raises(InvalidArgumentError):
        select_keyframes([0.0], [[1.0, 2.0], [3.0]], 0.1)
    with pytest.raises(InvalidArgumentError):
        reconstruct_keyframes(cast(Any, _none()), [], [])
    with pytest.raises(InvalidArgumentError):
        reconstruct_keyframes([0.0, 1.0], [[1.0], [2.0]], [])
    with pytest.raises(InvalidArgumentError):
        reconstruct_keyframes([0.0, 1.0], [[1.0], [2.0]], [0, 2])
    with pytest.raises(InvalidArgumentError):
        reconstruct_keyframes([0.0, 1.0], [[1.0], [2.0]], [1, 0])
    with pytest.raises(InvalidArgumentError):
        reconstruct_keyframes([0.0, 1.0], [[1.0], [2.0]], [-1, 1])


def test_loop_filter_deblock() -> None:
    frame = [x * 20 + y * 5 for y in range(8) for x in range(8)]
    original = list(frame)
    LoopFilter.deblock(frame, 8, 8, 4, 100)
    assert frame[0] != original[0] or frame[4] != original[4]

    horizontal = [0, 4]
    deblock(horizontal, 2, 1, 1, 10)
    assert horizontal == [1, 3]
    vertical = [0, 4]
    deblock(vertical, 1, 2, 1, 10)
    assert vertical == [1, 3]

    untouched = [0, 100]
    deblock(untouched, 2, 1, 1, 10)
    assert untouched == [0, 100]
    no_threshold = [0, 4]
    deblock(no_threshold, 2, 1, 1, 0)
    assert no_threshold == [0, 4]

    with pytest.raises(InvalidArgumentError):
        deblock(cast(Any, _none()), 2, 1, 1, 10)
    with pytest.raises(InvalidArgumentError):
        deblock([0, 1], 2, 2, 1, 10)
    with pytest.raises(InvalidArgumentError):
        deblock([0, 1], 2, 1, 0, 10)


def test_motion_predictor_translation_residual_and_validation() -> None:
    width = 8
    height = 8
    previous = bytearray(width * height)
    for y in range(height):
        for x in range(width):
            previous[y * width + x] = (x * 17 + y * 31 + x * y * 7) & 0xFF
    previous_bytes = bytes(previous)
    current = bytearray(width * height)
    for y in range(height):
        for x in range(2, width):
            current[y * width + x] = previous_bytes[y * width + x - 2]
    current_bytes = bytes(current)

    translation = find_best_translation(previous_bytes, current_bytes, width, height, 2)
    assert translation == (2, 0)
    assert MotionPredictor.find_best_translation(previous_bytes, current_bytes, width, height, 2) == (2, 0)
    prediction = MotionPredictor.predict(previous_bytes, width, height, 2, 0)
    assert prediction == current_bytes
    residual_frame = MotionPredictor.residual(previous_bytes, current_bytes, width, height, 1, -1)
    assert MotionPredictor.reconstruct(previous_bytes, residual_frame, width, height, 1, -1) == current_bytes

    zero_prediction = MotionPredictor.predict(bytes(range(4)), 2, 2, 3, 3)
    assert zero_prediction == b"\x00\x00\x00\x00"

    with pytest.raises(InvalidArgumentError):
        MotionPredictor.find_best_translation(cast(Any, _none()), current_bytes, width, height, 1)
    with pytest.raises(InvalidArgumentError):
        MotionPredictor.find_best_translation(previous_bytes, current_bytes, width, height, -1)
    with pytest.raises(InvalidArgumentError):
        MotionPredictor.predict(previous_bytes, width + 1, height, 0, 0)
    with pytest.raises(InvalidArgumentError):
        MotionPredictor.residual(previous_bytes, bytes(1), width, height, 0, 0)
    with pytest.raises(InvalidArgumentError):
        MotionPredictor.reconstruct(cast(Any, _none()), bytes(width * height), width, height, 0, 0)


def test_perceptual_weights_linear_apply_inverse_and_validation() -> None:
    weights = PerceptualWeights.linear(4, 1.0, 4.0)
    assert len(weights) == 4
    assert weights.weight(0) == pytest.approx(1.0, abs=1e-9)
    assert weights.weight(3) == pytest.approx(4.0, abs=1e-9)
    assert weights[1] == pytest.approx(2.0, abs=1e-9)
    assert list(weights) == pytest.approx([1.0, 2.0, 3.0, 4.0], abs=1e-9)
    coefficients = [10.0, 5.0, -2.0, 1.0]
    weighted = weights.apply(coefficients)
    restored = weights.inverse(weighted)
    _assert_close(coefficients, restored, 1e-9)
    assert weights.masking_threshold(3, 8.0) < weights.masking_threshold(0, 8.0)
    assert weights.masking_threshold(0, 8.0) == pytest.approx(8.0, abs=1e-12)
    assert PerceptualWeights.linear(1, 2.5, 9.0).weight(0) == pytest.approx(2.5, abs=1e-12)

    with pytest.raises(IndexOutOfBoundsError):
        weights.weight(4)
    with pytest.raises(IndexOutOfBoundsError):
        weights.weight(-1)
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights([])
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights([1.0, 0.0])
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights([1.0, -2.0])
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights([1.0, math.inf])
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights([1.0, math.nan])
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights.linear(0, 1.0, 4.0)
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights.linear(4, 0.0, 4.0)
    with pytest.raises(InvalidArgumentError):
        PerceptualWeights.linear(4, 1.0, math.inf)
    with pytest.raises(InvalidArgumentError):
        weights.apply(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        weights.apply([1.0])
    with pytest.raises(InvalidArgumentError):
        weights.inverse(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        weights.inverse([1.0, 2.0])


def test_predictive_filter_all_modes_and_validation() -> None:
    assert PredictiveFilter.NONE == 0
    assert PredictiveFilter.SUB == 1
    assert PredictiveFilter.UP == 2
    assert PredictiveFilter.AVERAGE == 3
    assert PredictiveFilter.PAETH == 4
    for filter_mode in range(PredictiveFilter.PAETH + 1):
        for left in range(0, 256, 37):
            for up in range(0, 256, 41):
                up_left = (left + up) // 2
                encoded = PredictiveFilter.encode(filter_mode, 173, left, up, up_left)
                assert PredictiveFilter.decode(filter_mode, encoded, left, up, up_left) == 173
    assert PredictiveFilter.predict(PredictiveFilter.NONE, 5, 7, 9) == 0
    assert PredictiveFilter.predict(PredictiveFilter.SUB, 5, 7, 9) == 5
    assert PredictiveFilter.predict(PredictiveFilter.UP, 5, 7, 9) == 7
    assert PredictiveFilter.predict(PredictiveFilter.AVERAGE, 5, 7, 9) == 6
    assert PredictiveFilter.predict(PredictiveFilter.PAETH, 10, 20, 15) == paeth(10, 20, 15)
    assert paeth(10, 20, 15) == 15
    assert paeth(10, 20, 20) == 10
    assert paeth(10, 20, 5) == 20
    assert PredictiveFilter.predict(PredictiveFilter.AVERAGE, -1, 0, 0) == 0x7FFFFFFF
    assert PredictiveFilter.encode(PredictiveFilter.SUB, 3, 5, 0, 0) == 254
    assert PredictiveFilter.decode(PredictiveFilter.SUB, 254, 5, 0, 0) == 3
    assert PredictiveFilter.Filter.PAETH is not None

    with pytest.raises(InvalidArgumentError):
        PredictiveFilter.predict(5, 0, 0, 0)
    with pytest.raises(InvalidArgumentError):
        PredictiveFilter.encode(-1, 0, 0, 0, 0)
    with pytest.raises(InvalidArgumentError):
        PredictiveFilter.decode(99, 0, 0, 0, 0)


def test_shape_binner() -> None:
    values = [0, 5, 9, 10, 15, 20, -5, 25]
    histogram = ShapeBinner.bin(values, 0, 20, 4)
    assert histogram == [3, 2, 1, 2]
    assert bin_values(values, 0, 20, 4) == histogram
    assert ShapeBinner.bin([5], 5, 5, 3) == [1, 0, 0]
    assert ShapeBinner.bin([], 0, 10, 2) == [0, 0]
    assert ShapeBinner.bin([10], 0, 10, 1) == [1]

    with pytest.raises(InvalidArgumentError):
        ShapeBinner.bin(cast(Any, _none()), 0, 20, 4)
    with pytest.raises(InvalidArgumentError):
        ShapeBinner.bin(values, 0, 20, 0)
    with pytest.raises(InvalidArgumentError):
        ShapeBinner.bin(values, 10, 0, 4)


def test_symplectic_integrator_energy_momentum_and_validation() -> None:
    def harmonic(step: int, dimension: int, positions: Any) -> float:
        return float(-positions[dimension])

    orbit = SymplecticIntegrator.simulate([1.0, 0.0], [0.0, 1.0], 2000, 0.01, harmonic)
    assert orbit.initial_energy > 0.0
    assert abs(orbit.final_energy - orbit.initial_energy) / orbit.initial_energy < 0.05
    assert isinstance(orbit.positions, tuple)
    assert isinstance(orbit.velocities, tuple)
    assert SymplecticIntegrator.Result is type(orbit)

    class FreeAcceleration:
        def accelerate(self, step: int, dimension: int, positions: Any) -> float:
            return 0.0

    inertial = simulate([0.0, 0.0], [1.0, 2.0], 100, 0.1, FreeAcceleration())
    assert inertial.initial_momentum == pytest.approx(inertial.final_momentum, abs=1e-12)
    assert inertial.positions == pytest.approx((10.0, 20.0), abs=1e-12)
    assert inertial.velocities == pytest.approx((1.0, 2.0), abs=1e-12)
    assert inertial.initial_energy == pytest.approx(2.5, abs=1e-12)

    with pytest.raises(InvalidArgumentError):
        simulate(cast(Any, _none()), [0.0], 1, 0.1, harmonic)
    with pytest.raises(InvalidArgumentError):
        simulate([0.0], cast(Any, _none()), 1, 0.1, harmonic)
    with pytest.raises(InvalidArgumentError):
        simulate([0.0], [0.0, 0.0], 1, 0.1, harmonic)
    with pytest.raises(InvalidArgumentError):
        simulate([0.0], [0.0], -1, 0.1, harmonic)
    with pytest.raises(InvalidArgumentError):
        simulate([0.0], [0.0], 1, 0.0, harmonic)
    with pytest.raises(InvalidArgumentError):
        simulate([0.0], [0.0], 1, math.inf, harmonic)
    with pytest.raises(InvalidArgumentError):
        simulate([0.0], [0.0], 1, 0.1, cast(Any, _none()))


def test_time_series_delta_of_delta_roundtrip_and_known_values() -> None:
    values = [1000, 1100, 1210, 1330, 1450, 1700, 1800, 1800, 1950]
    expected = [1000, 100, 10, 10, 0, 130, -150, -100, 150]
    encoded = delta_of_delta(values)
    assert encoded == expected
    assert inverse_delta_of_delta(encoded) == values
    assert delta_of_delta([]) == []
    assert inverse_delta_of_delta([]) == []
    assert delta_of_delta([1000]) == [1000]
    assert inverse_delta_of_delta([1000]) == [1000]

    wrapping = [0, (1 << 63) - 1, -(1 << 63)]
    assert inverse_delta_of_delta(delta_of_delta(wrapping)) == wrapping

    output = ByteArrayBitOutputStream()
    write_delta_of_delta(output, values)
    output.flush_bits()
    raw = output.to_bytes()
    assert len(raw) == 76
    decoded = read_delta_of_delta(ByteArrayBitInputStream(raw))
    assert decoded == values
    output_empty = ByteArrayBitOutputStream()
    write_delta_of_delta(output_empty, [])
    output_empty.flush_bits()
    assert read_delta_of_delta(ByteArrayBitInputStream(output_empty.to_bytes())) == []

    with pytest.raises(InvalidArgumentError):
        delta_of_delta(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        inverse_delta_of_delta(cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        write_delta_of_delta(ByteArrayBitOutputStream(), cast(Any, _none()))


def test_time_series_delta_of_delta_stream_golden_prefix() -> None:
    values = [1000, 1100, 1210, 1330, 1450, 1700, 1800, 1800, 1950]
    output = ByteArrayBitOutputStream()
    write_delta_of_delta(output, values)
    raw = output.to_bytes()
    expected_payload = b""
    expected_payload += (9).to_bytes(4, "big")
    for value in [1000, 100, 10, 10, 0, 130, -150, -100, 150]:
        expected_payload += zigzag_encode(value).to_bytes(8, "big")
    assert raw == expected_payload


def test_time_series_xor_doubles_roundtrip_and_validation() -> None:
    values = [
        0.0,
        -0.0,
        1.5,
        1.5,
        math.pi,
        -math.e,
        5e-324,
        1.7976931348623157e308,
        math.inf,
        -math.inf,
        math.nan,
        42.0,
        42.0,
    ]
    output = ByteArrayBitOutputStream()
    write_xor_doubles(output, values)
    output.flush_bits()
    decoded = read_xor_doubles(ByteArrayBitInputStream(output.to_bytes()))
    assert len(decoded) == len(values)
    for original, restored in zip(values, decoded):
        original_bits = struct.unpack(">Q", struct.pack(">d", original))[0]
        restored_bits = struct.unpack(">Q", struct.pack(">d", restored))[0]
        assert restored_bits == original_bits

    empty_output = ByteArrayBitOutputStream()
    write_xor_doubles(empty_output, [])
    empty_raw = empty_output.to_bytes()
    assert len(empty_raw) == 4
    assert read_xor_doubles(ByteArrayBitInputStream(empty_raw)) == []

    with pytest.raises(InvalidArgumentError):
        write_xor_doubles(ByteArrayBitOutputStream(), cast(Any, _none()))


def test_time_series_stream_malformed_counts_and_window() -> None:
    malformed_count = ByteArrayBitOutputStream()
    write_unsigned_long(malformed_count, 0xFFFFFFFF, 32)
    invalid_count_input = ByteArrayBitInputStream(malformed_count.to_bytes())
    with pytest.raises(InvalidArgumentError):
        read_delta_of_delta(invalid_count_input)
    with pytest.raises(InvalidArgumentError):
        read_xor_doubles(ByteArrayBitInputStream(malformed_count.to_bytes()))

    invalid_window = ByteArrayBitOutputStream()
    write_unsigned_long(invalid_window, 2, 32)
    write_unsigned_long(invalid_window, 0, 64)
    invalid_window.write_bit(Bit.TRUE)
    write_unsigned_long(invalid_window, 63, 6)
    write_unsigned_long(invalid_window, 63, 6)
    invalid_window.flush_bits()
    with pytest.raises(InvalidArgumentError):
        read_xor_doubles(ByteArrayBitInputStream(invalid_window.to_bytes()))


def test_time_series_xor_double_golden_zero_run() -> None:
    output = ByteArrayBitOutputStream()
    write_xor_doubles(output, [1.0, 1.0])
    raw = output.to_bytes()
    assert len(raw) == 13
    assert raw[:4] == (2).to_bytes(4, "big")
    assert raw[4:12] == struct.pack(">d", 1.0)
    assert raw[12] & 0x80 == 0


def test_wave_generator_waveforms_and_validation() -> None:
    sine = generate_sine(8, 1.0, 8.0, 1.0)
    assert len(sine) == 8
    for index in range(8):
        assert sine[index] == pytest.approx(math.sin(2.0 * math.pi * index / 8.0), abs=1e-9)
    square = generate_square(8, 1.0, 8.0, 1.0)
    assert square[0] == 1.0
    assert square[3] == 1.0
    assert square[4] == -1.0
    triangle = generate_triangle(8, 1.0, 8.0, 1.0)
    assert triangle[0] == pytest.approx(-1.0, abs=1e-9)
    assert triangle[2] == pytest.approx(0.0, abs=1e-9)
    assert triangle[4] == pytest.approx(1.0, abs=1e-9)
    assert WaveGenerator.generate_sine(4, 1.0, 8.0, 2.0) == pytest.approx(
        [2.0 * math.sin(2.0 * math.pi * index / 8.0) for index in range(4)], abs=1e-9
    )
    assert generate_sine(0, 1.0, 8.0, 1.0) == []
    assert generate_square(4, -1.0, 8.0, 1.0) == pytest.approx(WaveGenerator.generate_square(4, -1.0, 8.0, 1.0))

    with pytest.raises(InvalidArgumentError):
        generate_sine(-1, 1.0, 8.0, 1.0)
    with pytest.raises(InvalidArgumentError):
        generate_sine(4, 1.0, 0.0, 1.0)
    with pytest.raises(InvalidArgumentError):
        generate_square(4, 1.0, math.inf, 1.0)
    with pytest.raises(InvalidArgumentError):
        generate_triangle(4, math.nan, 8.0, 1.0)
    with pytest.raises(InvalidArgumentError):
        generate_triangle(4, math.inf, 8.0, 1.0)


def test_xor_rollback_delta() -> None:
    base = bytes([1, 2, 3, 4])
    current = bytes([1, 9, 3, 8])
    difference = xor_delta(base, current)
    assert XorRollbackDelta.delta(base, current) == difference
    assert XorRollbackDelta.apply(base, difference) == current
    assert XorRollbackDelta.apply(current, difference) == base
    assert xor_delta(b"", b"") == b""
    assert XorRollbackDelta.apply(b"", b"") == b""
    assert XorRollbackDelta.apply(base, XorRollbackDelta.delta(current, base)) == current

    with pytest.raises(InvalidArgumentError):
        xor_delta(cast(Any, _none()), base)
    with pytest.raises(InvalidArgumentError):
        xor_delta(base, cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        xor_delta(base, bytes(2))
    with pytest.raises(InvalidArgumentError):
        XorRollbackDelta.apply(base, cast(Any, _none()))
    with pytest.raises(InvalidArgumentError):
        XorRollbackDelta.apply(cast(Any, _none()), base)
    with pytest.raises(InvalidArgumentError):
        XorRollbackDelta.apply(base, bytes(3))


def test_time_series_unsigned_long_helpers_available() -> None:
    output = ByteArrayBitOutputStream()
    write_unsigned_long(output, 7, 6)
    output.flush_bits()
    assert read_unsigned_long(ByteArrayBitInputStream(output.to_bytes()), 6) == 7
    assert to_unsigned_64(to_signed_64(-1)) == (1 << 64) - 1
