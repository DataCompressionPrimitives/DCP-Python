"""Tests for image and video DCP-Python examples, mirroring Java/Rust coverage."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from dcp.entities.bit import BitStreamCodec
from dcp.entities.codes import LzCodec, RangeCodec
from dcp.entities.signal import DiscreteCosineTransform
from dcp.errors import InvalidArgumentError
from dcp.util import zigzag_order
from examples import example_streams
from examples.common import fixture_path
from examples.image.jpeg2000_encoder import Jpeg2000Encoder
from examples.image.jpeg2000_example import Jpeg2000Example
from examples.image.jpeg_encoder import JpegEncoder
from examples.image.jpeg_encoding_example import JpegEncodingExample
from examples.image.lvq_image_example import LvqImageExample
from examples.image.png_decoder import PngDecoder
from examples.image.png_decoding_example import PngDecodingExample
from examples.image.png_writer import PngWriter
from examples.video.mp4_bp_frame_example import Mp4BpFrameExample
from examples.video.next_gen_video_example import NextGenVideoExample
from examples.video.vvc_frame_codec import VvcFrameCodec
from examples.video.vvc_frame_example import VvcFrameExample


@dataclass(frozen=True)
class DecodedJpeg:
    width: int
    height: int
    gray: list[int]


@dataclass(frozen=True)
class _JpegComponent:
    identifier: int
    h: int
    v: int
    quant_id: int


@dataclass(frozen=True)
class _ScanComponent:
    comp_index: int
    dc_id: int
    ac_id: int


class _Huffman:
    def __init__(self, counts: Sequence[int], values: Sequence[int]) -> None:
        self._by_length: list[list[tuple[int, int]]] = [[] for _ in range(17)]
        code = 0
        value_index = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                symbol = values[value_index]
                value_index += 1
                self._by_length[length].append((code, symbol))
                code += 1
            code <<= 1

    def decode(self, reader: _EntropyReader) -> int:
        code = 0
        for length in range(1, 17):
            code = (code << 1) | reader.read_bit()
            for candidate, symbol in self._by_length[length]:
                if candidate == code:
                    return symbol
        raise ValueError("Invalid JPEG Huffman code.")


class _EntropyReader:
    def __init__(self, data: bytes, position: int) -> None:
        self._data = data
        self._position = position
        self._current = 0
        self._bits_left = 0

    def _read_entropy_byte(self) -> int:
        if self._position >= len(self._data):
            raise ValueError("Truncated JPEG entropy stream.")
        byte = self._data[self._position]
        self._position += 1
        if byte == 0xFF:
            while self._position < len(self._data) and self._data[self._position] == 0xFF:
                self._position += 1
            if self._position >= len(self._data):
                raise ValueError("Truncated JPEG entropy stream.")
            following = self._data[self._position]
            self._position += 1
            if following == 0x00:
                byte = 0xFF
            else:
                raise ValueError("Unexpected JPEG marker in entropy stream.")
        return byte

    def read_bit(self) -> int:
        if self._bits_left == 0:
            self._current = self._read_entropy_byte()
            self._bits_left = 8
        bit = (self._current >> (self._bits_left - 1)) & 1
        self._bits_left -= 1
        return bit

    def read_bits(self, count: int) -> int:
        value = 0
        for _ in range(count):
            value = (value << 1) | self.read_bit()
        return value


def _be_u16(data: bytes, offset: int) -> int:
    return (data[offset] << 8) | data[offset + 1]


def _clamp_jpeg_sample(value: float) -> int:
    return max(0, min(255, math.floor(value + 0.5)))


def _extend_jpeg_amplitude(bits: int, size: int) -> int:
    if size > 0 and bits < (1 << (size - 1)):
        return bits - ((1 << size) - 1)
    return bits


def _sample_plane(
    plane: Sequence[int],
    plane_width: int,
    plane_height: int,
    x: int,
    y: int,
    h: int,
    v: int,
    max_h: int,
    max_v: int,
) -> int:
    sx = min(plane_width - 1, (x * h) // max_h)
    sy = min(plane_height - 1, (y * v) // max_v)
    return plane[sy * plane_width + sx]


def _decode_jpeg_block(
    reader: _EntropyReader,
    dc_table: _Huffman,
    ac_table: _Huffman,
    quant: Sequence[int],
    zigzag: Sequence[int],
    predictor: int,
) -> tuple[list[int], int]:
    coefficients = [0.0] * 64
    dc_symbol = dc_table.decode(reader)
    if dc_symbol == 0:
        dc_difference = 0
    else:
        dc_difference = _extend_jpeg_amplitude(reader.read_bits(dc_symbol), dc_symbol)
    predictor += dc_difference
    coefficients[0] = float(predictor * quant[0])
    k = 1
    while k < 64:
        symbol = ac_table.decode(reader)
        run = symbol >> 4
        size = symbol & 0x0F
        if size == 0:
            if run == 15:
                k += 16
                continue
            break
        k += run
        if k >= 64:
            break
        value = _extend_jpeg_amplitude(reader.read_bits(size), size)
        coefficients[zigzag[k]] = float(value * quant[k])
        k += 1
    spatial = DiscreteCosineTransform.inverse_2d(coefficients, 8)
    block = [_clamp_jpeg_sample(spatial[index] + 128.0) for index in range(64)]
    return block, predictor


def _decode_jpeg_rgb(data: bytes) -> tuple[int, int, list[tuple[int, int, int]]]:
    if len(data) < 2 or data[0] != 0xFF or data[1] != 0xD8:
        raise ValueError("Invalid JPEG signature.")
    quant_tables: list[list[int]] = [[0] * 64 for _ in range(4)]
    dc_tables: list[_Huffman | None] = [None] * 4
    ac_tables: list[_Huffman | None] = [None] * 4
    components: list[_JpegComponent] = []
    width = 0
    height = 0
    scan_components: list[_ScanComponent] = []
    entropy_start = 0
    position = 2
    while position + 1 < len(data):
        if data[position] != 0xFF:
            position += 1
            continue
        marker_pos = position + 1
        while marker_pos < len(data) and data[marker_pos] == 0xFF:
            marker_pos += 1
        if marker_pos >= len(data):
            break
        marker = data[marker_pos]
        position = marker_pos + 1
        if marker == 0xD9:
            break
        if marker == 0xD8 or 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if position + 2 > len(data):
            break
        length = _be_u16(data, position)
        payload_start = position + 2
        payload_end = position + length
        if payload_end > len(data):
            raise ValueError("Truncated JPEG segment.")
        payload = data[payload_start:payload_end]
        if marker == 0xDB:
            index = 0
            while index < len(payload):
                info = payload[index]
                index += 1
                precision = info >> 4
                table_id = info & 0x0F
                quant_table = quant_tables[table_id]
                for slot in range(64):
                    if precision == 0:
                        quant_table[slot] = payload[index]
                        index += 1
                    else:
                        quant_table[slot] = _be_u16(payload, index)
                        index += 2
        elif marker == 0xC4:
            index = 0
            while index < len(payload):
                info = payload[index]
                index += 1
                table_class = info >> 4
                table_id = info & 0x0F
                counts = payload[index : index + 16]
                index += 16
                total = sum(counts)
                values = payload[index : index + total]
                index += total
                huffman_table = _Huffman(counts, values)
                if table_class == 0:
                    dc_tables[table_id] = huffman_table
                else:
                    ac_tables[table_id] = huffman_table
        elif marker == 0xC0:
            if payload[0] != 8:
                raise ValueError("Unsupported JPEG precision.")
            height = _be_u16(payload, 1)
            width = _be_u16(payload, 3)
            component_count = payload[5]
            for component_number in range(component_count):
                offset = 6 + component_number * 3
                sampling = payload[offset + 1]
                components.append(
                    _JpegComponent(
                        identifier=payload[offset],
                        h=sampling >> 4,
                        v=sampling & 0x0F,
                        quant_id=payload[offset + 2],
                    )
                )
        elif marker == 0xDA:
            scan_count = payload[0]
            for scan_number in range(scan_count):
                offset = 1 + scan_number * 2
                component_id = payload[offset]
                tables = payload[offset + 1]
                comp_index = next(
                    component_index
                    for component_index, candidate_component in enumerate(components)
                    if candidate_component.identifier == component_id
                )
                scan_components.append(
                    _ScanComponent(
                        comp_index=comp_index,
                        dc_id=tables >> 4,
                        ac_id=tables & 0x0F,
                    )
                )
            entropy_start = payload_end
            break
        position = payload_end

    zigzag = zigzag_order(8)
    max_h = max(component.h for component in components)
    max_v = max(component.v for component in components)
    mcu_x_count = (width + max_h * 8 - 1) // (max_h * 8)
    mcu_y_count = (height + max_v * 8 - 1) // (max_v * 8)
    plane_widths: list[int] = []
    plane_heights: list[int] = []
    planes: list[list[int]] = []
    for plane_component in components:
        plane_width = mcu_x_count * plane_component.h * 8
        plane_height = mcu_y_count * plane_component.v * 8
        plane_widths.append(plane_width)
        plane_heights.append(plane_height)
        planes.append([0] * (plane_width * plane_height))

    predictors = [0] * len(components)
    reader = _EntropyReader(data, entropy_start)
    for mcu_y in range(mcu_y_count):
        for mcu_x in range(mcu_x_count):
            for scan_entry in scan_components:
                scan_component = components[scan_entry.comp_index]
                dc_table = dc_tables[scan_entry.dc_id]
                ac_table = ac_tables[scan_entry.ac_id]
                if dc_table is None or ac_table is None:
                    raise ValueError("Missing JPEG Huffman table.")
                quant = quant_tables[scan_component.quant_id]
                for v in range(scan_component.v):
                    for h in range(scan_component.h):
                        block, predictor = _decode_jpeg_block(
                            reader,
                            dc_table,
                            ac_table,
                            quant,
                            zigzag,
                            predictors[scan_entry.comp_index],
                        )
                        predictors[scan_entry.comp_index] = predictor
                        block_x = (mcu_x * scan_component.h + h) * 8
                        block_y = (mcu_y * scan_component.v + v) * 8
                        plane_width = plane_widths[scan_entry.comp_index]
                        plane = planes[scan_entry.comp_index]
                        for row in range(8):
                            for column in range(8):
                                plane[(block_y + row) * plane_width + block_x + column] = block[row * 8 + column]

    rgb: list[tuple[int, int, int]] = []
    for y in range(height):
        for x in range(width):
            if len(components) == 1:
                value = _sample_plane(
                    planes[0],
                    plane_widths[0],
                    plane_heights[0],
                    x,
                    y,
                    1,
                    1,
                    max_h,
                    max_v,
                )
                rgb.append((value, value, value))
            else:
                luma = float(
                    _sample_plane(
                        planes[0],
                        plane_widths[0],
                        plane_heights[0],
                        x,
                        y,
                        components[0].h,
                        components[0].v,
                        max_h,
                        max_v,
                    )
                )
                cb = (
                    float(
                        _sample_plane(
                            planes[1],
                            plane_widths[1],
                            plane_heights[1],
                            x,
                            y,
                            components[1].h,
                            components[1].v,
                            max_h,
                            max_v,
                        )
                    )
                    - 128.0
                )
                cr = (
                    float(
                        _sample_plane(
                            planes[2],
                            plane_widths[2],
                            plane_heights[2],
                            x,
                            y,
                            components[2].h,
                            components[2].v,
                            max_h,
                            max_v,
                        )
                    )
                    - 128.0
                )
                red = _clamp_jpeg_sample(luma + 1.402 * cr)
                green = _clamp_jpeg_sample(luma - 0.344136 * cb - 0.714136 * cr)
                blue = _clamp_jpeg_sample(luma + 1.772 * cb)
                rgb.append((red, green, blue))
    return width, height, rgb


def _decode_jpeg_gray(data: bytes) -> DecodedJpeg:
    width, height, rgb = _decode_jpeg_rgb(data)
    gray = [(299 * red + 587 * green + 114 * blue + 500) // 1000 for red, green, blue in rgb]
    return DecodedJpeg(width=width, height=height, gray=gray)


def _sample_crop(
    source: Sequence[int],
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    offset_x: int,
    offset_y: int,
) -> list[int]:
    result = [0] * (target_width * target_height)
    for y in range(target_height):
        for x in range(target_width):
            sx = min(source_width - 1, max(0, offset_x + x))
            sy = min(source_height - 1, max(0, offset_y + y))
            result[y * target_width + x] = source[sy * source_width + sx]
    return result


def _fixture_grayscale_crop(
    width: int,
    height: int,
    offset_x: int,
    offset_y: int,
) -> list[int]:
    source = fixture_path("public/libjpeg-turbo/testorig.jpg").read_bytes()
    image = _decode_jpeg_gray(source)
    return _sample_crop(
        image.gray,
        image.width,
        image.height,
        width,
        height,
        offset_x,
        offset_y,
    )


def test_png_round_trip_all_filters_and_invalid_input() -> None:
    width = 20
    height = 20
    pixels = PngDecodingExample.sample_image(width, height)
    png = PngWriter.write_rgb(width, height, pixels, [0, 1, 2, 3, 4])
    image = PngDecoder.decode(png)
    assert image.width == width
    assert image.height == height
    for index in range(len(pixels)):
        assert (image.argb[index] & 0xFFFFFF) == pixels[index]
        assert ((image.argb[index] >> 24) & 0xFF) == 0xFF
    assert len(png) > 8
    with pytest.raises(InvalidArgumentError):
        PngDecoder.decode(b"\x01\x02\x03")
    with pytest.raises(InvalidArgumentError):
        PngDecoder.decode(png[:-20])

    summary = PngDecodingExample.run()
    assert summary.width == 16
    assert summary.height == 12
    assert summary.png_bytes == len(png) or summary.png_bytes > 8
    assert summary.pixels_match


def test_pngsuite_basn2c08_matches_reference_pixels() -> None:
    png = fixture_path("public/pngsuite/basn2c08.png").read_bytes()
    decoded = PngDecoder.decode(png)
    assert decoded.width == 32
    assert decoded.height == 32
    expected = [
        (0, 0xFFFFFFFF),
        (32 * 32 - 1, 0xFF000000),
        (16 * 32 + 16, 0xFFEFFFFF),
        (1 * 32 + 1, 0xFFFFFFDE),
        (7 * 32 + 15, 0xFFFFFF10),
        (24 * 32 + 8, 0xFFF7F7F7),
    ]
    for index, argb in expected:
        assert decoded.argb[index] == argb
    sum_r = 0
    sum_g = 0
    sum_b = 0
    for pixel in decoded.argb:
        assert ((pixel >> 24) & 0xFF) == 0xFF
        sum_r += (pixel >> 16) & 0xFF
        sum_g += (pixel >> 8) & 0xFF
        sum_b += pixel & 0xFF
    assert sum_r == 195_840
    assert sum_g == 195_840
    assert sum_b == 195_840


def test_jpeg_encoder_produces_decodable_baseline_grayscale() -> None:
    width = 64
    height = 48
    pixels = JpegEncodingExample.sample_grayscale(width, height)
    jpeg = JpegEncoder.encode(width, height, pixels)
    assert jpeg[0] == 0xFF
    assert jpeg[1] == 0xD8
    assert jpeg[-2] == 0xFF
    assert jpeg[-1] == 0xD9
    assert len(jpeg) < len(pixels)
    decoded = _decode_jpeg_gray(jpeg)
    assert decoded.width == width
    assert decoded.height == height
    error = 0
    for index in range(len(pixels)):
        error += abs(pixels[index] - decoded.gray[index])
    mean_error = error / len(pixels)
    assert mean_error < 12.0, f"mean absolute error too high: {mean_error}"

    summary = JpegEncodingExample.run()
    assert summary.width == width
    assert summary.height == height
    assert summary.jpeg_bytes == len(jpeg)
    assert summary.raw_bytes == len(pixels)


def test_jpeg_encoder_on_libjpeg_turbo_fixture() -> None:
    source = fixture_path("public/libjpeg-turbo/testorig.jpg").read_bytes()
    assert len(source) > 1000
    assert source[0] == 0xFF
    assert source[1] == 0xD8
    original = _decode_jpeg_gray(source)
    assert original.width == 227
    assert original.height == 149
    gray = original.gray
    jpeg = JpegEncoder.encode(227, 149, gray)
    decoded = _decode_jpeg_gray(jpeg)
    assert decoded.width == 227
    assert decoded.height == 149
    error = 0
    for index in range(len(gray)):
        error += abs(gray[index] - decoded.gray[index])
    mean_error = error / len(gray)
    assert mean_error < 12.0, f"existing-image JPEG error too high: {mean_error}"
    assert len(jpeg) < len(gray)


def test_jpeg2000_wavelet_round_trip_and_public_image() -> None:
    width = 64
    height = 48
    pixels = JpegEncodingExample.sample_grayscale(width, height)
    encoded = Jpeg2000Encoder.encode(width, height, pixels, 3, 6.0)
    decoded = Jpeg2000Encoder.decode(encoded)
    assert len(decoded) == len(pixels)
    psnr = Jpeg2000Example.psnr(pixels, decoded)
    assert psnr > 25.0, f"JPEG 2000 example PSNR too low: {psnr}"
    assert len(encoded) < len(pixels)
    with pytest.raises(InvalidArgumentError):
        Jpeg2000Encoder.encode(width, height, pixels, 5, 6.0)
    with pytest.raises(InvalidArgumentError):
        Jpeg2000Encoder.decode(b"bad")

    summary = Jpeg2000Example.run()
    assert summary.width == width
    assert summary.height == height
    assert summary.psnr > 25.0
    assert summary.encoded_bytes < summary.raw_bytes

    crop = _fixture_grayscale_crop(width, height, 20, 10)
    encoded = Jpeg2000Encoder.encode(width, height, crop, 3, 8.0)
    decoded = Jpeg2000Encoder.decode(encoded)
    psnr = Jpeg2000Example.psnr(crop, decoded)
    assert psnr > 20.0, f"public-image JPEG 2000 PSNR too low: {psnr}"
    assert len(encoded) < len(crop)


def test_lvq_image_round_trip_and_public_image() -> None:
    width = 64
    height = 48
    pixels = LvqImageExample.sample_image(width, height)
    encoded = LvqImageExample.encode(width, height, pixels, 4, 32, 4)
    decoded = LvqImageExample.decode(encoded)
    assert len(decoded) == len(pixels)
    psnr = LvqImageExample.psnr(pixels, decoded)
    assert psnr > 20.0, f"PSNR too low: {psnr}"
    assert len(encoded) < len(pixels) // 2

    summary = LvqImageExample.run()
    assert summary.width == width
    assert summary.height == height
    assert summary.psnr > 20.0

    crop = _fixture_grayscale_crop(width, height, 20, 10)
    encoded = LvqImageExample.encode(width, height, crop, 4, 32, 4)
    decoded = LvqImageExample.decode(encoded)
    psnr = LvqImageExample.psnr(crop, decoded)
    assert psnr > 18.0, f"public-image LVQ PSNR too low: {psnr}"
    assert len(encoded) < len(crop) // 2

    with pytest.raises(InvalidArgumentError):
        LvqImageExample.encode(65, 48, pixels, 4, 32, 4)
    with pytest.raises(InvalidArgumentError):
        LvqImageExample.encode(width, height, pixels, 4, 0, 4)


def test_mp4_bp_frames_round_trip_and_public_pan() -> None:
    frames = [Mp4BpFrameExample.sample_frame(frame) for frame in range(8)]
    encoded = Mp4BpFrameExample.encode(frames)
    decoded = Mp4BpFrameExample.decode(encoded)
    for index in range(len(frames)):
        assert decoded[index] == frames[index], f"frame {index}"
    assert len(encoded) < len(frames) * 1024 // 2
    with pytest.raises(InvalidArgumentError):
        Mp4BpFrameExample.encode(frames[:3])
    with pytest.raises(InvalidArgumentError):
        Mp4BpFrameExample.decode(b"bad")

    summary = Mp4BpFrameExample.run()
    assert summary.frame_count == 8
    assert summary.raw_bytes == 8 * 1024
    assert summary.encoded_bytes == len(encoded)
    assert summary.exact

    source = fixture_path("public/libjpeg-turbo/testorig.jpg").read_bytes()
    image = _decode_jpeg_gray(source)
    pan_frames: list[bytes] = []
    for frame in range(8):
        crop = _sample_crop(
            image.gray,
            image.width,
            image.height,
            32,
            32,
            frame * 3,
            frame * 2,
        )
        pan_frames.append(bytes(value & 0xFF for value in crop))
    encoded = Mp4BpFrameExample.encode(pan_frames)
    decoded = Mp4BpFrameExample.decode(encoded)
    for index in range(len(pan_frames)):
        assert decoded[index] == pan_frames[index], f"public image frame {index}"
    assert len(encoded) < 8192


def test_vvc_style_intra_frames_round_trip_and_public_image() -> None:
    width = 64
    height = 48
    pixels = JpegEncodingExample.sample_grayscale(width, height)
    encoded = VvcFrameCodec.encode(width, height, pixels, 6.0)
    decoded = VvcFrameCodec.decode(encoded)
    assert len(decoded) == len(pixels)
    psnr = VvcFrameExample.psnr(pixels, decoded)
    assert psnr > 25.0, f"VVC example PSNR too low: {psnr}"
    assert len(encoded) < len(pixels)
    with pytest.raises(InvalidArgumentError):
        VvcFrameCodec.encode(width, height, pixels, 0.0)
    with pytest.raises(InvalidArgumentError):
        VvcFrameCodec.decode(b"bad")

    summary = VvcFrameExample.run()
    assert summary.width == width
    assert summary.height == height
    assert summary.psnr > 25.0
    assert summary.encoded_bytes < summary.raw_bytes

    crop = _fixture_grayscale_crop(width, height, 20, 10)
    encoded = VvcFrameCodec.encode(width, height, crop, 8.0)
    decoded = VvcFrameCodec.decode(encoded)
    psnr = VvcFrameExample.psnr(crop, decoded)
    assert psnr > 20.0, f"public-image VVC PSNR too low: {psnr}"
    assert len(encoded) < len(crop)


def test_next_gen_video_pipeline_combines_all_components() -> None:
    result = NextGenVideoExample.run()
    assert result.frame_count == 8
    assert result.mp4_exact
    assert result.mp4_bytes > 0
    assert result.latent_values == 32 * 32
    assert result.latent_max_error >= 0
    assert result.grain_samples == 32 * 32
    assert result.vvc_psnr > 18.0, f"VVC PSNR too low: {result.vvc_psnr}"


def test_public_video_and_image_fixtures_round_trip_with_core_codecs() -> None:
    fixtures = [
        "public/videolan/90rotation.mp4",
        "public/videolan/bbb_360p.vvc",
        "public/openjpeg/gray.j2k",
        "public/libjpeg-turbo/testorig.jpg",
    ]
    for relative in fixtures:
        payload = fixture_path(relative).read_bytes()
        assert len(payload) > 0
        for codec_factory in (RangeCodec, LzCodec):
            codec: BitStreamCodec[int | None] = codec_factory()
            encoded = example_streams.encode(codec, payload)
            decoded = example_streams.decode(codec, encoded, len(payload))
            assert decoded == payload, f"{relative} {type(codec).__name__}"

    mp4 = fixture_path("public/videolan/90rotation.mp4").read_bytes()
    assert len(mp4) > 1000
    assert mp4[4:8] == b"ftyp"
    vvc = fixture_path("public/videolan/bbb_360p.vvc").read_bytes()
    assert len(vvc) > 1000
    assert b"\x00\x00\x00\x01" in vvc
    j2k = fixture_path("public/openjpeg/gray.j2k").read_bytes()
    assert len(j2k) > 20
    assert j2k[0] == 0xFF
    assert j2k[1] == 0x4F
