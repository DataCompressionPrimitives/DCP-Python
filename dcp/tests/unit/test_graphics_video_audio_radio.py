"""Tests for graphics, video, audio and radio entity primitives."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import pytest

from dcp.entities.audio import FactorizedRvq, SemanticAudioRvq, SinusoidalVocoder
from dcp.entities.audio.factorized_rvq import Result as RvqResult
from dcp.entities.audio.semantic_audio_rvq import SKIP_TOKEN
from dcp.entities.audio.semantic_audio_rvq import Frame as AudioRvqFrame
from dcp.entities.audio.sinusoidal_vocoder import Frame as VocoderFrame
from dcp.entities.audio.sinusoidal_vocoder import Sinusoid
from dcp.entities.bit import ProgressiveHint
from dcp.entities.graphics import (
    BlendshapeMask,
    GaussianSplatLod,
    MeshletClusterPage,
    Morton3D,
    MotionMatchingIndex,
    OctahedralNormal,
    OctahedralNormalTransform,
    PoseSpaceDeformation,
    QuaternionSpline,
    SmallestThreeQuaternion,
    SmallestThreeQuaternionTransform,
    SphericalHarmonicProbe,
    SplatAttributeAtlas,
    TextureBlockTranscoder,
    VirtualTextureMipDelta,
)
from dcp.entities.graphics.gaussian_splat_lod import Cluster, Splat
from dcp.entities.graphics.motion_matching_index import Match
from dcp.entities.graphics.texture_block_transcoder import Format
from dcp.entities.radio import AprsBase91, Ft8CrcFrame, Ft8Ldpc, XorFountainCodec
from dcp.entities.radio.xor_fountain_codec import (
    Decoder as FountainDecoder,
)
from dcp.entities.radio.xor_fountain_codec import (
    Hint as FountainHint,
)
from dcp.entities.radio.xor_fountain_codec import (
    StreamCodec as FountainStreamCodec,
)
from dcp.entities.radio.xor_fountain_codec import (
    Symbol as FountainSymbol,
)
from dcp.entities.video import FilmGrainSideChannel, LatentTemporalConditioner
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError, InvalidStateError
from dcp.io.impl import ByteArrayBitInputStream, ByteArrayBitOutputStream


def _assert_close(actual: Sequence[float], expected: Sequence[float], tolerance: float = 1.0e-6) -> None:
    assert len(actual) == len(expected)
    for actual_value, expected_value in zip(actual, expected):
        assert abs(actual_value - expected_value) <= tolerance


def _snr(expected: Sequence[int], actual: Sequence[int]) -> float:
    signal = 0.0
    noise = 0.0
    for expected_value, actual_value in zip(expected, actual):
        signal += float(expected_value) * float(expected_value)
        difference = float(expected_value) - float(actual_value)
        noise += difference * difference
    if noise == 0.0:
        return 99.0
    return 10.0 * math.log10(signal / noise)


def test_package_nested_type_aliases() -> None:
    assert getattr(GaussianSplatLod, "Splat") is Splat
    assert getattr(GaussianSplatLod, "Cluster") is Cluster
    assert getattr(MotionMatchingIndex, "Match") is Match
    assert getattr(TextureBlockTranscoder, "Format") is Format
    assert getattr(FactorizedRvq, "Result") is RvqResult
    assert getattr(SemanticAudioRvq, "Frame") is AudioRvqFrame
    assert getattr(SinusoidalVocoder, "Frame") is VocoderFrame
    assert getattr(SinusoidalVocoder, "Sinusoid") is Sinusoid
    assert getattr(XorFountainCodec, "Symbol") is FountainSymbol
    assert getattr(XorFountainCodec, "Decoder") is FountainDecoder
    assert getattr(XorFountainCodec, "Hint") is FountainHint
    assert getattr(XorFountainCodec, "StreamCodec") is FountainStreamCodec


# ---------------------------------------------------------------------------
# Graphics
# ---------------------------------------------------------------------------


def test_blendshape_masks_validation_and_enforcement() -> None:
    groups = [[0, 1], [2, 3, 4]]
    assert BlendshapeMask.is_valid(0, groups)
    assert BlendshapeMask.is_valid((1 << 0) | (1 << 4), groups)
    assert not BlendshapeMask.is_valid((1 << 0) | (1 << 1), groups)
    assert BlendshapeMask.enforce((1 << 0) | (1 << 1) | (1 << 2) | (1 << 4), groups) == ((1 << 0) | (1 << 2))
    assert BlendshapeMask.combine((1 << 0), (1 << 1) | (1 << 2), groups) == ((1 << 0) | (1 << 2))
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(-1, groups)
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(0, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(0, [None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(0, [[]])
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(0, [[-1]])
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(0, [[31]])
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.is_valid(0, [[1, 1]])
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.combine(-1, 0, groups)
    with pytest.raises(InvalidArgumentError):
        BlendshapeMask.combine(0, -1, groups)


def test_morton3d_encode_decode_and_stable_sort() -> None:
    assert Morton3D.encode(0, 0, 0) == 0
    assert Morton3D.encode(1, 0, 0) == 1
    assert Morton3D.encode(0, 1, 0) == 2
    assert Morton3D.encode(0, 0, 1) == 4
    assert Morton3D.encode(1, 1, 1) == 7
    points = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [(1 << 21) - 1, (1 << 20) - 1, (1 << 19) - 1],
    ]
    for point in points:
        code = Morton3D.encode(point[0], point[1], point[2])
        assert Morton3D.decode(code) == (point[0], point[1], point[2])
    x = [3, 0, 1, 2]
    y = [0, 1, 0, 1]
    z = [0, 1, 2, 0]
    order = Morton3D.sort_order(x, y, z)
    assert len(order) == 4
    previous = -1
    for index in order:
        code = Morton3D.encode(x[index], y[index], z[index])
        assert code >= previous
        previous = code
    assert Morton3D.sort_order([1, 1], [1, 1], [1, 1]) == [0, 1]
    assert Morton3D.sort_order([], [], []) == []
    with pytest.raises(InvalidArgumentError):
        Morton3D.encode(-1, 0, 0)
    with pytest.raises(InvalidArgumentError):
        Morton3D.encode(1 << 21, 0, 0)
    with pytest.raises(InvalidArgumentError):
        Morton3D.decode(-1)
    with pytest.raises(InvalidArgumentError):
        Morton3D.sort_order(None, [], [])  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Morton3D.sort_order([0], [0, 0], [0])


def test_meshlet_cluster_page_local_indices_and_positions() -> None:
    global_indices = [10, 11, 10, 12]
    global_positions = [0.0] * 39
    for vertex in range(13):
        global_positions[vertex * 3] = float(vertex)
        global_positions[vertex * 3 + 1] = vertex * 2.0
        global_positions[vertex * 3 + 2] = vertex * -1.0
    page = MeshletClusterPage.build(3, 4, global_indices, global_positions)
    assert page.page_id == 3
    assert page.vertex_count == 3
    assert len(page.local_indices) == 4
    assert page.local_indices == (0, 1, 0, 2)
    assert page.predictors == (0, 1, 0, 2)
    assert page.position(1) == (11.0, 22.0, -11.0)
    assert page.position(0) == (10.0, 20.0, -10.0)
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(-1, 4, global_indices, global_positions)
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(0, 0, global_indices, global_positions)
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(0, 4, None, global_positions)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(0, 4, global_indices, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(0, 4, global_indices, [0.0, 0.0])
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(0, 4, [-1], global_positions)
    with pytest.raises(InvalidArgumentError):
        MeshletClusterPage.build(0, 1, [0, 1], global_positions)
    with pytest.raises(IndexOutOfBoundsError):
        page.position(-1)
    with pytest.raises(IndexOutOfBoundsError):
        page.position(3)


def test_motion_matching_index_nearest_and_validation() -> None:
    index = MotionMatchingIndex([[0.0, 0.0], [1.0, 0.0], [4.0, 5.0], [1.0, 1.0]])
    assert index.size == 4
    assert index.dimensions == 2
    nearest = index.find_nearest([0.9, 0.1])
    assert nearest.index == 1
    assert nearest.distance == pytest.approx(math.sqrt(0.02), abs=1.0e-6)
    tie = index.find_nearest([0.5, 0.0])
    assert tie.index == 0
    with pytest.raises(InvalidArgumentError):
        MotionMatchingIndex(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        MotionMatchingIndex([])
    with pytest.raises(InvalidArgumentError):
        MotionMatchingIndex([[]])
    with pytest.raises(InvalidArgumentError):
        MotionMatchingIndex([[1.0], [1.0, 2.0]])
    with pytest.raises(InvalidArgumentError):
        MotionMatchingIndex([[float("nan")]])
    with pytest.raises(InvalidArgumentError):
        index.find_nearest(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        index.find_nearest([1.0])
    with pytest.raises(InvalidArgumentError):
        index.find_nearest([float("nan"), 0.0])


def test_octahedral_normal_accuracy_and_validation() -> None:
    normals = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.48, -0.64, 0.6),
        (-0.3, 0.4, -0.8660254),
    ]
    expected_packed = [
        524800,
        1048575,
        525311,
        524288,
        1048064,
        512,
        329358,
        947331,
    ]
    for normal, expected in zip(normals, expected_packed):
        packed = OctahedralNormal.pack(normal[0], normal[1], normal[2], 10)
        assert packed == expected
        unpacked = OctahedralNormal.unpack(packed, 10)
        dot = unpacked[0] * normal[0] + unpacked[1] * normal[1] + unpacked[2] * normal[2]
        assert dot > 0.999, f"Normal dot too low: {dot}"
    zero = OctahedralNormal.unpack(OctahedralNormal.pack(0.0, 0.0, 0.0, 10), 10)
    assert zero[2] == pytest.approx(1.0, abs=0.01)
    source_normal = (0.3, -0.5, 0.8)
    source_length = math.sqrt(sum(component * component for component in source_normal))
    for bits in range(OctahedralNormal.MINIMUM_BITS, OctahedralNormal.MAXIMUM_BITS + 1):
        packed = OctahedralNormal.pack(source_normal[0], source_normal[1], source_normal[2], bits)
        assert 0 <= packed < (1 << (2 * bits))
        unpacked = OctahedralNormal.unpack(packed, bits)
        dot = sum(unpacked[axis] * source_normal[axis] / source_length for axis in range(3))
        assert dot > 0.9
    with pytest.raises(InvalidArgumentError):
        OctahedralNormal.pack(0.0, 0.0, 1.0, 1)
    with pytest.raises(InvalidArgumentError):
        OctahedralNormal.unpack(0, 16)
    with pytest.raises(InvalidArgumentError):
        OctahedralNormal.pack(float("nan"), 0.0, 1.0, 8)


def test_smallest_three_quaternion_accuracy_and_validation() -> None:
    quaternions = [
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, -1.0),
        (0.5, 0.5, 0.5, 0.5),
        (0.1, -0.3, 0.7, -0.5),
        (-0.7071, 0.7071, 0.0, 0.0),
        (0.0, 0.0, 0.999, 0.04),
    ]
    expected_packed = [
        -2145384445,
        -2145384445,
        -629760604,
        491862330,
        -2145386496,
        -2027943934,
    ]
    for quaternion, expected in zip(quaternions, expected_packed):
        norm = math.sqrt(sum(component * component for component in quaternion))
        packed = SmallestThreeQuaternion.pack(
            quaternion[0] / norm,
            quaternion[1] / norm,
            quaternion[2] / norm,
            quaternion[3] / norm,
        )
        assert packed == expected
        unpacked = SmallestThreeQuaternion.unpack(packed)
        dot = abs(sum(unpacked[i] * quaternion[i] for i in range(4))) / norm
        assert dot > 0.995, f"Quaternion dot too low: {dot}"
        unpacked_norm = math.sqrt(sum(component * component for component in unpacked))
        assert unpacked_norm == pytest.approx(1.0, abs=0.01)
    with pytest.raises(InvalidArgumentError):
        SmallestThreeQuaternion.pack(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(InvalidArgumentError):
        SmallestThreeQuaternion.pack(float("nan"), 0.0, 0.0, 1.0)


def _write_float(output: ByteArrayBitOutputStream, value: float) -> None:
    import struct

    raw = struct.unpack(">I", struct.pack(">f", value))[0]
    for shift in (24, 16, 8, 0):
        output.write_byte((raw >> shift) & 0xFF)


def _read_float(data: bytes, offset: int) -> float:
    import struct

    raw = (
        ((data[offset] & 0xFF) << 24)
        | ((data[offset + 1] & 0xFF) << 16)
        | ((data[offset + 2] & 0xFF) << 8)
        | (data[offset + 3] & 0xFF)
    )
    return float(struct.unpack(">f", raw.to_bytes(4, "big"))[0])


def test_graphics_transform_roundtrips() -> None:
    quaternions = [
        (0.0, 0.0, 0.0, 1.0),
        (0.2, -0.4, 0.6, 0.66),
        (0.5, 0.5, 0.5, 0.5),
    ]
    quaternion_output = ByteArrayBitOutputStream()
    for quaternion in quaternions:
        for value in quaternion:
            _write_float(quaternion_output, value)
    quaternion_bytes = quaternion_output.to_bytes()
    quaternion_transform = SmallestThreeQuaternionTransform()
    packed_output = ByteArrayBitOutputStream()
    quaternion_transform.forward(
        packed_output,
        ByteArrayBitInputStream(quaternion_bytes),
        len(quaternions),
    )
    packed = packed_output.to_bytes()
    assert len(packed) == len(quaternions) * 4
    assert packed == bytes([128, 32, 8, 3, 236, 141, 234, 67, 218, 118, 157, 164])
    restored_output = ByteArrayBitOutputStream()
    quaternion_transform.inverse(
        restored_output,
        ByteArrayBitInputStream(packed),
        len(quaternions),
    )
    restored = restored_output.to_bytes()
    assert len(restored) == len(quaternion_bytes)
    for q in range(len(quaternions)):
        dot_value = 0.0
        for component in range(4):
            offset = q * 16 + component * 4
            dot_value += _read_float(quaternion_bytes, offset) * _read_float(restored, offset)
        assert abs(dot_value) > 0.995

    normals = [
        (0.0, 0.0, 1.0),
        (0.48, -0.64, 0.6),
        (-0.3, 0.4, -0.8660254),
    ]
    normal_output = ByteArrayBitOutputStream()
    for normal in normals:
        for value in normal:
            _write_float(normal_output, value)
    normal_bytes = normal_output.to_bytes()
    normal_transform = OctahedralNormalTransform()
    assert normal_transform.bits_per_component == 10
    packed_normals_output = ByteArrayBitOutputStream()
    normal_transform.forward(
        packed_normals_output,
        ByteArrayBitInputStream(normal_bytes),
        len(normals),
    )
    packed_normals = packed_normals_output.to_bytes()
    assert len(packed_normals) == len(normals) * 4
    assert packed_normals == bytes([0, 8, 2, 0, 0, 5, 6, 142, 0, 14, 116, 131])
    restored_normals_output = ByteArrayBitOutputStream()
    normal_transform.inverse(
        restored_normals_output,
        ByteArrayBitInputStream(packed_normals),
        len(normals),
    )
    restored_normals = restored_normals_output.to_bytes()
    assert len(restored_normals) == len(normal_bytes)
    for n in range(len(normals)):
        dot_value = 0.0
        for component in range(3):
            offset = n * 12 + component * 4
            dot_value += _read_float(normal_bytes, offset) * _read_float(restored_normals, offset)
        assert dot_value > 0.995

    with pytest.raises(InvalidArgumentError):
        OctahedralNormalTransform(1)
    with pytest.raises(InvalidArgumentError):
        OctahedralNormalTransform(16)
    with pytest.raises(InvalidArgumentError):
        normal_transform.forward(ByteArrayBitOutputStream(), ByteArrayBitInputStream(b""), -1)
    with pytest.raises(InvalidArgumentError):
        normal_transform.forward(ByteArrayBitOutputStream(), ByteArrayBitInputStream(b""), None)
    with pytest.raises(InvalidArgumentError):
        quaternion_transform.inverse(
            ByteArrayBitOutputStream(),
            ByteArrayBitInputStream(b""),
            None,
        )
    assert isinstance(OctahedralNormalTransform(8).bits_per_component, int)


def test_gaussian_splat_lod_sort_clusters_and_residuals() -> None:
    splats = [
        Splat([3, 0, 1], [1, 1, 1], 1, 0.5, [1, 2, 3]),
        Splat([0, 0, 0], [2, 2, 2], 2, 0.8, [2, 4, 6]),
        Splat([1, 2, 3], [3, 3, 3], 3, 0.3, [3, 6, 9]),
        Splat([2, 1, 2], [4, 4, 4], 4, 0.9, [4, 8, 12]),
    ]
    sorted_splats = GaussianSplatLod.sort_by_morton(splats)
    assert len(sorted_splats) == 4
    assert sorted_splats[0].position == (0.0, 0.0, 0.0)
    clusters = GaussianSplatLod.build_clusters(splats, 2)
    assert len(clusters) == 2
    for cluster in clusters:
        assert cluster.child_count == 2
        reconstructed = cluster.reconstruct_child_positions()
        children = cluster.children
        maximum_error = 0.0
        for child in range(len(children)):
            original_position = children[child].position
            assert len(reconstructed[child]) == 3
            for axis in range(3):
                maximum_error = max(
                    maximum_error,
                    abs(original_position[axis] - reconstructed[child][axis]),
                )
        assert maximum_error == 0.0
        assert len(cluster.position_residuals[0]) == 3
        assert cluster.parent.packed_rotation == children[0].packed_rotation
        assert cluster.parent.position == pytest.approx(
            tuple(sum(child.position[axis] for child in children) / len(children) for axis in range(3))
        )
    assert GaussianSplatLod.build_clusters([], 2) == []
    assert GaussianSplatLod.sort_by_morton([]) == []
    with pytest.raises(InvalidArgumentError):
        GaussianSplatLod.sort_by_morton(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        GaussianSplatLod.sort_by_morton([None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        GaussianSplatLod.build_clusters(None, 2)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        GaussianSplatLod.build_clusters(splats, 0)
    with pytest.raises(InvalidArgumentError):
        Splat([0, 0], [0, 0, 0], 0, 0.5, [0, 0, 0])
    with pytest.raises(InvalidArgumentError):
        Splat([0, 0, 0], [0, 0], 0, 0.5, [0, 0, 0])
    with pytest.raises(InvalidArgumentError):
        Splat([0, 0, 0], [0, 0, 0], 0, 0.5, None)  # type: ignore[arg-type]
    assert isinstance(splats[0].position, tuple)
    assert Splat([0, 0, 0], [1, 1, 1], 0, 0.5, []).spherical_harmonics == ()
    with pytest.raises(InvalidArgumentError):
        GaussianSplatLod.build_clusters(
            [
                Splat([0, 0, 0], [0, 0, 0], 0, 0.5, [0, 0]),
                Splat([0, 0, 0], [0, 0, 0], 0, 0.5, [0, 0, 0]),
            ],
            2,
        )


def test_splat_attribute_atlas_wavelet_and_validation() -> None:
    splats = [
        Splat([1, 2, 3], [0.1, 0.2, 0.3], 1, 0.5, [1, 2, 3]),
        Splat([2, 3, 4], [0.4, 0.5, 0.6], 2, 0.7, [4, 5, 6]),
        Splat([3, 4, 5], [0.7, 0.8, 0.9], 3, 0.9, [7, 8, 9]),
    ]
    atlas = SplatAttributeAtlas.from_splats(splats)
    assert atlas.channels == 10
    assert atlas.width == 2
    assert atlas.height == 2
    assert atlas.plane(0) == (1.0, 2.0, 3.0, 0.0)
    assert atlas.plane(6) == (0.5, 0.7, 0.9, 0.0)
    forward = atlas.wavelet_forward()
    inverse = forward.wavelet_inverse()
    for channel in range(atlas.channels):
        original = atlas.plane(channel)
        restored = inverse.plane(channel)
        _assert_close(restored, original, 0.01)
    odd = SplatAttributeAtlas(3, 1, 1, [[1.5, -2.25, 3.75]])
    assert odd.wavelet_forward().plane(0) == odd.plane(0)
    empty_atlas = SplatAttributeAtlas.from_splats([])
    assert empty_atlas.width == 1
    assert empty_atlas.height == 1
    assert empty_atlas.channels == 10
    assert empty_atlas.plane(0) == (0.0,)
    with pytest.raises(InvalidArgumentError):
        SplatAttributeAtlas.from_splats(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SplatAttributeAtlas(0, 1, 1, [[0.0]])
    with pytest.raises(InvalidArgumentError):
        SplatAttributeAtlas(1, 1, 0, [])
    with pytest.raises(InvalidArgumentError):
        SplatAttributeAtlas(1, 1, 1, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SplatAttributeAtlas(1, 1, 1, [None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        SplatAttributeAtlas(1, 1, 1, [[1.0, 2.0]])
    with pytest.raises(IndexOutOfBoundsError):
        atlas.plane(-1)
    with pytest.raises(IndexOutOfBoundsError):
        atlas.plane(10)


def test_pose_space_deformation_and_validate() -> None:
    identity = PoseSpaceDeformation.identity()
    assert PoseSpaceDeformation.transform_point(identity, 2, 3, 4) == pytest.approx((2.0, 3.0, 4.0))
    translation = [
        1.0,
        0.0,
        0.0,
        10.0,
        0.0,
        1.0,
        0.0,
        20.0,
        0.0,
        0.0,
        1.0,
        30.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    mixed = PoseSpaceDeformation.blend_matrices([identity, translation], [0.5, 0.5])
    assert PoseSpaceDeformation.transform_point(mixed, 1, 1, 1) == pytest.approx((6.0, 11.0, 16.0), abs=1.0e-5)
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices(None, [])  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([], [])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([identity], [])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([[0.0] * 3], [1.0])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([identity], [-1.0])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([identity], [0.0])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([identity], [float("nan")])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.blend_matrices([[float("inf")] + [0.0] * 15], [1.0])
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.transform_point(None, 0, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.transform_point([0.0] * 3, 0, 0, 0)
    with pytest.raises(InvalidArgumentError):
        PoseSpaceDeformation.transform_point([0.0] * 16, 0, 0, 0)


def test_quaternion_spline_slerp() -> None:
    identity = (0.0, 0.0, 0.0, 1.0)
    rotation = (
        0.0,
        math.sin(math.pi / 4.0),
        0.0,
        math.cos(math.pi / 4.0),
    )
    _assert_close(QuaternionSpline.slerp(identity, rotation, 0.0), identity, 1.0e-5)
    _assert_close(QuaternionSpline.slerp(identity, rotation, 1.0), rotation, 1.0e-5)
    halfway = QuaternionSpline.slerp(identity, rotation, 0.5)
    norm = math.sqrt(sum(component * component for component in halfway))
    assert norm == pytest.approx(1.0, abs=1.0e-5)
    assert halfway[1] > 0.0 and halfway[3] > 0.0
    negated = (0.0, -rotation[1], 0.0, -rotation[3])
    same_arc = QuaternionSpline.slerp(identity, negated, 0.5)
    assert same_arc[1] == pytest.approx(halfway[1], abs=1.0e-5)
    assert same_arc[3] == pytest.approx(halfway[3], abs=1.0e-5)
    with pytest.raises(InvalidArgumentError):
        QuaternionSpline.slerp(None, rotation, 0.5)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        QuaternionSpline.slerp(identity, (0.0, 0.0, 0.0), 0.5)
    with pytest.raises(InvalidArgumentError):
        QuaternionSpline.slerp(identity, rotation, -0.1)
    with pytest.raises(InvalidArgumentError):
        QuaternionSpline.slerp(identity, rotation, 1.1)
    with pytest.raises(InvalidArgumentError):
        QuaternionSpline.slerp((0.0, 0.0, 0.0, 0.0), rotation, 0.5)
    with pytest.raises(InvalidArgumentError):
        QuaternionSpline.slerp(identity, rotation, float("nan"))


def test_spherical_harmonic_probe_evaluate_and_validation() -> None:
    dc = [1.0] + [0.0] * 8
    constant_probe = SphericalHarmonicProbe(dc)
    assert constant_probe.evaluate(0.0, 0.0, 1.0) == pytest.approx(0.28209479177387814, abs=1.0e-12)
    directional = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    probe = SphericalHarmonicProbe(directional)
    along_x = probe.evaluate(1.0, 0.0, 0.0)
    opposite = probe.evaluate(-1.0, 0.0, 0.0)
    assert opposite == pytest.approx(-along_x, abs=1.0e-12)
    assert along_x > 0.0
    assert isinstance(constant_probe.coefficients, tuple)
    with pytest.raises(InvalidArgumentError):
        SphericalHarmonicProbe(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SphericalHarmonicProbe([0.0] * 8)
    with pytest.raises(InvalidArgumentError):
        SphericalHarmonicProbe([float("nan")] + [0.0] * 8)
    with pytest.raises(InvalidArgumentError):
        probe.evaluate(float("nan"), 0.0, 0.0)
    with pytest.raises(InvalidArgumentError):
        probe.evaluate(0.0, 0.0, 0.0)


def test_texture_block_transcoder_roundtrip_and_validation() -> None:
    selectors = [index % 4 for index in range(16)]
    block = TextureBlockTranscoder(0xF800, 0x07E0, selectors)
    assert block.endpoint0 == 0xF800
    assert block.endpoint1 == 0x07E0
    assert block.selectors == tuple(selectors)
    assert Format.BC7.tag == 1
    assert Format.ASTC.tag == 2
    assert Format.ETC2.tag == 3
    for format_value in (Format.BC7, Format.ASTC, Format.ETC2):
        payload = block.transcode(format_value)
        assert len(payload) == 9
        assert payload[0] == format_value.tag
        restored = TextureBlockTranscoder.from_transcoded(payload)
        assert restored.endpoint0 == block.endpoint0
        assert restored.endpoint1 == block.endpoint1
        assert restored.selectors == tuple(selectors)
    known = block.transcode(Format.BC7)
    assert known[:5] == bytes([1, 0xF8, 0x00, 0x07, 0xE0])
    packed = 0
    for index, selector in enumerate(selectors):
        packed |= selector << (index * 2)
    assert known[5:] == packed.to_bytes(4, "big")
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder(0x10000, 0, selectors)
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder(0, -1, selectors)
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder(0, 0, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder(0, 0, [0] * 15)
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder(0, 0, [4] + [0] * 15)
    with pytest.raises(InvalidArgumentError):
        block.transcode(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder.from_transcoded(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder.from_transcoded(b"\x00" * 8)
    with pytest.raises(InvalidArgumentError):
        TextureBlockTranscoder.from_transcoded(bytes([9, 0, 0, 0, 0, 0, 0, 0, 0]))


def test_virtual_texture_mip_delta_roundtrip_and_validation() -> None:
    parent = b"\x01\x02\x03\x04"
    child = b"\x01\x05\x03\x06"
    delta = VirtualTextureMipDelta.delta(parent, child)
    assert VirtualTextureMipDelta.apply(parent, delta) == child
    assert VirtualTextureMipDelta.apply(child, delta) == parent
    assert VirtualTextureMipDelta.delta(b"", b"") == b""
    with pytest.raises(InvalidArgumentError):
        VirtualTextureMipDelta.delta(None, child)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        VirtualTextureMipDelta.delta(parent, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        VirtualTextureMipDelta.delta(parent, b"\x00\x00")
    with pytest.raises(InvalidArgumentError):
        VirtualTextureMipDelta.apply(parent, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        VirtualTextureMipDelta.apply(None, child)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        VirtualTextureMipDelta.apply(parent, b"\x00\x00\x00")


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------


def test_film_grain_side_channel_determinism_and_validation() -> None:
    grain = FilmGrainSideChannel(100, 64, 42)
    assert grain.intensity == 100
    assert grain.correlation == 64
    assert grain.seed == 42
    first = grain.generate(16)
    assert first[:8] == [145, 120, 117, 144, 153, 142, 135, 151]
    assert first == grain.generate(16)
    assert len(first) == 16
    assert all(0 <= sample <= 255 for sample in first)
    silent = FilmGrainSideChannel(0, 64, 1).generate(4)
    assert silent == [128, 128, 128, 128]
    assert grain.generate(0) == []
    assert FilmGrainSideChannel(100, 64, 0).generate(8) == FilmGrainSideChannel(100, 64, 0x9E3779B97F4A7C15).generate(8)
    assert FilmGrainSideChannel(10, 20, 0).generate(4) != FilmGrainSideChannel(10, 20, 1).generate(4)
    with pytest.raises(InvalidArgumentError):
        FilmGrainSideChannel(-1, 0, 0)
    with pytest.raises(InvalidArgumentError):
        FilmGrainSideChannel(256, 0, 0)
    with pytest.raises(InvalidArgumentError):
        FilmGrainSideChannel(0, -1, 0)
    with pytest.raises(InvalidArgumentError):
        FilmGrainSideChannel(0, 256, 0)
    with pytest.raises(InvalidArgumentError):
        grain.generate(-1)


def test_latent_temporal_conditioner_and_refresh() -> None:
    frames = [0] * 32
    for frame in range(16):
        frames[frame * 2] = frame * 100
        frames[frame * 2 + 1] = frame * -50
    latent = LatentTemporalConditioner.downsample8(frames, 2)
    assert latent == [350, -175, 1150, -575]
    expanded = LatentTemporalConditioner.upsample8(latent, 16, 2)
    assert len(expanded) == len(frames)
    for frame in range(16):
        assert expanded[frame * 2] == latent[(frame // 8) * 2]
    clamped = LatentTemporalConditioner.upsample8([70000, -70000], 8, 2)
    assert clamped[0] == 32767
    assert clamped[1] == -32768
    assert LatentTemporalConditioner.upsample8(latent, 0, 2) == []
    rounding = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]
    assert LatentTemporalConditioner.downsample8(rounding, 2)[0] == 5
    inter = [1, 1, 2, 2, 3, 3]
    intra = [9, 9, 8, 8, 7, 7]
    assert LatentTemporalConditioner.blend_refresh(inter, intra, 2, [True, False, True]) == [9, 9, 2, 2, 7, 7]
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.downsample8(None, 2)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.downsample8([0] * 3, 2)
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.downsample8(frames, 0)
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.upsample8(None, 8, 2)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.upsample8([0, 0], 8, 0)
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.upsample8([], 8, 2)
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.blend_refresh(
            None,  # type: ignore[arg-type]
            intra,
            2,
            [True, False, True],
        )
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.blend_refresh(inter, [0, 0], 2, [True, False, True])
    with pytest.raises(InvalidArgumentError):
        LatentTemporalConditioner.blend_refresh(inter, intra, 2, [True, False])


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------


def test_factorized_rvq_quantize_reconstruct_and_validation() -> None:
    codebooks = [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.5, 0.5], [-0.5, 0.5]],
    ]
    result = FactorizedRvq.quantize([1.25, 0.75], codebooks)
    assert result.indices == (0, 0)
    assert result.reconstruction == pytest.approx((1.5, 0.5), abs=1.0e-6)
    assert FactorizedRvq.reconstruct(result.indices, codebooks) == pytest.approx(result.reconstruction, abs=1.0e-6)
    exact = FactorizedRvq.quantize([1.0, 0.0], codebooks)
    assert exact.indices == (0, FactorizedRvq.SKIP)
    assert exact.reconstruction == pytest.approx((1.0, 0.0), abs=1.0e-6)
    assert FactorizedRvq.reconstruct(exact.indices, codebooks) == pytest.approx(exact.reconstruction, abs=1.0e-6)
    zero = FactorizedRvq.quantize([0.0, 0.0], codebooks)
    assert zero.indices == (FactorizedRvq.SKIP, FactorizedRvq.SKIP)
    assert zero.reconstruction == pytest.approx((0.0, 0.0), abs=1.0e-6)
    assert FactorizedRvq.normalize([3.0, 4.0]) == pytest.approx((0.6, 0.8), abs=1.0e-6)
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.normalize(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.normalize([0.0, 0.0])
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.normalize([float("nan")])
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize(None, codebooks)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([], codebooks)
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([0.0, 0.0], None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([0.0, 0.0], [])
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([0.0, 0.0], [None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([0.0, 0.0], [[]])
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([0.0, 0.0], [[[1.0]]])
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([0.0, 0.0], [[[float("nan"), 0.0]]])
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.quantize([float("nan"), 0.0], codebooks)
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.reconstruct(None, codebooks)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.reconstruct([1], codebooks)
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.reconstruct([2, 0], codebooks)
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.reconstruct([0, 0], [None, None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        FactorizedRvq.reconstruct([], [])


def test_semantic_audio_rvq_framing_and_reconstruction() -> None:
    semantic = [[1.0, 0.0], [0.0, 1.0]]
    scales = [
        [[[0.5, 0.5]]],
        [[[0.25, 0.25]]],
    ]
    vector = [1.75, 0.75]
    frame = SemanticAudioRvq.quantize_frame(vector, semantic, scales)
    assert frame.dimension == 2
    assert frame.semantic_index == 0
    assert frame.scale_indices[0] == (0,)
    assert frame.scale_indices[1] == (0,)
    prefixes = SemanticAudioRvq.progressive_reconstruction(frame, semantic, scales)
    assert len(prefixes) == 3
    assert prefixes[0] == pytest.approx((1.0, 0.0), abs=1.0e-6)
    assert prefixes[1] == pytest.approx((1.5, 0.5), abs=1.0e-6)
    assert prefixes[2] == pytest.approx((1.75, 0.75), abs=1.0e-6)
    assert SemanticAudioRvq.reconstruct(frame, semantic, scales) == pytest.approx(tuple(vector), abs=1.0e-6)
    output = ByteArrayBitOutputStream()
    SemanticAudioRvq.write_frame(output, frame)
    decoded = SemanticAudioRvq.read_frame(ByteArrayBitInputStream(output.to_bytes()))
    assert decoded == frame
    assert SemanticAudioRvq.reconstruct(decoded, semantic, scales) == pytest.approx(tuple(vector), abs=1.0e-6)
    exact = SemanticAudioRvq.quantize_frame([1.0, 0.0], semantic, scales)
    assert exact.scale_indices[0] == (FactorizedRvq.SKIP,)
    assert exact.scale_indices[1] == (FactorizedRvq.SKIP,)
    assert SemanticAudioRvq.reconstruct(exact, semantic, scales) == pytest.approx((1.0, 0.0), abs=1.0e-6)
    output = ByteArrayBitOutputStream()
    SemanticAudioRvq.write_frame(output, exact)
    decoded_exact = SemanticAudioRvq.read_frame(ByteArrayBitInputStream(output.to_bytes()))
    assert decoded_exact.scale_indices[0][0] == FactorizedRvq.SKIP
    assert decoded_exact.scale_indices[1][0] == FactorizedRvq.SKIP

    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(None, semantic, scales)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame([], semantic, scales)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame([float("nan"), 0.0], semantic, scales)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, None, scales)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, [], scales)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, [[1.0, 0.0, 0.0]], scales)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, semantic, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, semantic, [None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, semantic, [[]])
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.quantize_frame(vector, semantic, [[None]])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.reconstruct(None, semantic, scales)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.reconstruct(AudioRvqFrame(2, 2, [[0], [0]]), semantic, scales)
    assert SemanticAudioRvq.reconstruct(AudioRvqFrame(2, 0, [[0]]), semantic, scales) == pytest.approx(
        (1.5, 0.5), abs=0.0
    )
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.reconstruct(AudioRvqFrame(2, 0, [[0], [0], [0]]), semantic, scales)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.write_frame(None, frame)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.write_frame(ByteArrayBitOutputStream(), None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.read_frame(None)  # type: ignore[arg-type]
    assert SKIP_TOKEN == 65535
    with pytest.raises(InvalidArgumentError):
        AudioRvqFrame(0, 0, [])
    with pytest.raises(InvalidArgumentError):
        AudioRvqFrame(2, -1, [])
    with pytest.raises(InvalidArgumentError):
        AudioRvqFrame(2, 0, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        AudioRvqFrame(2, 0, [None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        AudioRvqFrame(2, 0, [[65535]])


def test_semantic_audio_rvq_progressive_hint_quality_layers() -> None:
    semantic = [[1.0, 0.0], [0.0, 1.0]]
    scales = [
        [[[0.5, 0.5]]],
        [[[0.25, 0.25]]],
    ]
    vector = [1.75, 0.75]
    full = SemanticAudioRvq.quantize_frame(vector, semantic, scales)
    all_prefixes = SemanticAudioRvq.progressive_reconstruction(full, semantic, scales)
    semantic_only = ProgressiveHint(2, max_quality_layer=0)
    semantic_prefixes = SemanticAudioRvq.progressive_reconstruction(full, semantic, scales, semantic_only)
    assert len(semantic_prefixes) == 1
    assert semantic_prefixes[0] == pytest.approx(all_prefixes[0], abs=0.0)
    assert SemanticAudioRvq.reconstruct(full, semantic, scales, semantic_only) == pytest.approx(
        all_prefixes[0], abs=0.0
    )
    first_scale = ProgressiveHint(2, max_quality_layer=1)
    first_scale_prefixes = SemanticAudioRvq.progressive_reconstruction(full, semantic, scales, first_scale)
    assert len(first_scale_prefixes) == 2
    assert first_scale_prefixes[1] == pytest.approx(all_prefixes[1], abs=0.0)
    assert SemanticAudioRvq.reconstruct(full, semantic, scales, first_scale) == pytest.approx(all_prefixes[1], abs=0.0)
    output = ByteArrayBitOutputStream()
    SemanticAudioRvq.write_frame(output, full)
    full_bytes = output.to_bytes()
    prefix = SemanticAudioRvq.read_frame(ByteArrayBitInputStream(full_bytes), first_scale)
    assert len(prefix.scale_indices) == 1
    assert prefix.scale_indices[0] == (0,)
    assert SemanticAudioRvq.reconstruct(prefix, semantic, scales, first_scale) == pytest.approx(
        all_prefixes[1], abs=0.0
    )
    output = ByteArrayBitOutputStream()
    SemanticAudioRvq.write_frame(output, full, first_scale)
    written_prefix = SemanticAudioRvq.read_frame(ByteArrayBitInputStream(output.to_bytes()))
    assert len(written_prefix.scale_indices) == 1
    assert SemanticAudioRvq.reconstruct(written_prefix, semantic, scales) == pytest.approx(all_prefixes[1], abs=0.0)
    output = ByteArrayBitOutputStream()
    SemanticAudioRvq.write_frame(output, full, semantic_only)
    semantic_frame = SemanticAudioRvq.read_frame(ByteArrayBitInputStream(output.to_bytes()))
    assert semantic_frame.scale_indices == ()
    assert SemanticAudioRvq.reconstruct(semantic_frame, semantic, scales) == pytest.approx(all_prefixes[0], abs=0.0)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.progressive_reconstruction(full, semantic, scales, None)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.reconstruct(full, semantic, scales, None)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.write_frame(ByteArrayBitOutputStream(), full, None)
    with pytest.raises(InvalidArgumentError):
        SemanticAudioRvq.read_frame(ByteArrayBitInputStream(b""), None)


def test_sinusoidal_vocoder_analysis_synthesis_and_framing() -> None:
    sample_rate = 8000
    frame_length = 256
    frequencies = [
        14.0 * sample_rate / frame_length,
        35.0 * sample_rate / frame_length,
        54.0 * sample_rate / frame_length,
    ]
    amplitudes = [12000.0, 6000.0, 3000.0]
    phases = [0.3, -0.7, 1.1]
    samples: list[int] = []
    for sample in range(frame_length):
        value = 0.0
        for tone in range(len(frequencies)):
            value += amplitudes[tone] * math.sin(
                2.0 * math.pi * frequencies[tone] * sample / sample_rate + phases[tone]
            )
        samples.append(int(math.floor(value + 0.5)))
    frame = SinusoidalVocoder.analyze(samples, sample_rate, len(frequencies))
    assert frame.sample_count == frame_length
    assert frame.sample_rate == sample_rate
    assert len(frame.sinusoids) == len(frequencies)
    matched = [False] * len(frequencies)
    for sinusoid in frame.sinusoids:
        for tone in range(len(frequencies)):
            if not matched[tone] and abs(sinusoid.frequency_hz - frequencies[tone]) < 1.0:
                matched[tone] = True
                assert sinusoid.amplitude == pytest.approx(amplitudes[tone], abs=50.0)
                break
    assert all(matched)
    synthesized = SinusoidalVocoder.synthesize(frame)
    assert _snr(samples, synthesized) > 25.0
    output = ByteArrayBitOutputStream()
    SinusoidalVocoder.encode_to(output, frame)
    encoded = output.to_bytes()
    decoded = SinusoidalVocoder.decode_from(ByteArrayBitInputStream(encoded))
    assert decoded.sample_rate == frame.sample_rate
    assert decoded.sample_count == frame.sample_count
    assert len(decoded.sinusoids) == len(frame.sinusoids)
    decoded_samples = SinusoidalVocoder.synthesize(decoded)
    assert _snr(samples, decoded_samples) > 20.0
    for tone in range(len(frame.sinusoids)):
        assert frame.sinusoids[tone].frequency_hz == pytest.approx(decoded.sinusoids[tone].frequency_hz, abs=0.11)
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.analyze(None, 8000, 3)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.analyze([], 8000, 3)
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.analyze([0] * 32, 0, 3)
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.analyze([0] * 32, 8000, 0)
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.analyze([0] * 32, 8000, 65)
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.analyze([0] * 4, 8000, 4)
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.synthesize(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.encode_to(None, frame)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.encode_to(ByteArrayBitOutputStream(), None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.decode_from(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Sinusoid(-1.0, 10.0, 0.0)
    with pytest.raises(InvalidArgumentError):
        Sinusoid(1.0, -1.0, 0.0)
    with pytest.raises(InvalidArgumentError):
        Sinusoid(1.0, 1.0, float("nan"))
    with pytest.raises(InvalidArgumentError):
        VocoderFrame(0, 128, [])
    with pytest.raises(InvalidArgumentError):
        VocoderFrame(1_000_001, 128, [])
    with pytest.raises(InvalidArgumentError):
        VocoderFrame(8000, 0, [])
    with pytest.raises(InvalidArgumentError):
        VocoderFrame(8000, 128, [None])  # type: ignore[list-item]
    with pytest.raises(InvalidArgumentError):
        VocoderFrame(8000, 128, [Sinusoid(1.0, 1.0, 0.0)] * 65)
    overflow_output = ByteArrayBitOutputStream()
    with pytest.raises(InvalidArgumentError):
        SinusoidalVocoder.encode_to(overflow_output, VocoderFrame(8000, 128, [Sinusoid(1.0, 1.0e9, 0.0)]))


# ---------------------------------------------------------------------------
# Radio
# ---------------------------------------------------------------------------


def test_aprs_base91_roundtrip_and_validation() -> None:
    assert AprsBase91.encode(0, 4) == "!!!!"
    assert AprsBase91.decode("!!!!") == 0
    for value in (1, 90, 91, 123456, 753570):
        encoded = AprsBase91.encode(value, 4)
        assert len(encoded) == 4
        assert AprsBase91.decode(encoded) == value
        assert 33 <= ord(encoded[0]) <= 123
    assert AprsBase91.decode(AprsBase91.encode(123456789, 9)) == 123456789
    assert AprsBase91.decode("!!!!!") == 0
    with pytest.raises(InvalidArgumentError):
        AprsBase91.encode(-1, 4)
    with pytest.raises(InvalidArgumentError):
        AprsBase91.encode(0, 0)
    with pytest.raises(InvalidArgumentError):
        AprsBase91.encode(0, 11)
    with pytest.raises(InvalidArgumentError):
        AprsBase91.encode(91 * 91, 2)
    with pytest.raises(InvalidArgumentError):
        AprsBase91.encode(0, 10)
    with pytest.raises(InvalidArgumentError):
        AprsBase91.decode(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        AprsBase91.decode("")
    with pytest.raises(InvalidArgumentError):
        AprsBase91.decode("!" * 11)
    with pytest.raises(InvalidArgumentError):
        AprsBase91.decode("!!!! ")


def _published_cq_payload() -> list[bool]:
    message = bytes([0x00, 0x00, 0x00, 0x20, 0x4D, 0xEF, 0x1A, 0x8A, 0x19, 0x88])
    payload: list[bool] = []
    for bit in range(Ft8CrcFrame.PAYLOAD_BITS):
        payload.append(((message[bit // 8] & 0xFF) >> (7 - (bit % 8)) & 1) != 0)
    return payload


def _pack_bools(bits: Sequence[bool]) -> bytes:
    packed = bytearray((len(bits) + 7) // 8)
    for bit, value in enumerate(bits):
        if value:
            packed[bit // 8] |= 0x80 >> (bit % 8)
    return bytes(packed)


def test_ft8_crc_frame_published_cq_and_validation() -> None:
    payload = _published_cq_payload()
    assert Ft8CrcFrame.compute_crc(payload) == 0xB2E
    message = Ft8CrcFrame.append_crc(payload)
    assert len(message) == Ft8CrcFrame.MESSAGE_BITS
    crc = 0
    for bit in range(Ft8CrcFrame.PAYLOAD_BITS, Ft8CrcFrame.MESSAGE_BITS):
        crc = (crc << 1) | (1 if message[bit] else 0)
    assert crc == 0xB2E
    assert Ft8CrcFrame.verify(message)

    payload_bits = [(bit * 37) % 5 == 0 for bit in range(Ft8CrcFrame.PAYLOAD_BITS)]
    crc_value = Ft8CrcFrame.compute_crc(payload_bits)
    assert 0 <= crc_value < (1 << Ft8CrcFrame.CRC_BITS)
    message = Ft8CrcFrame.append_crc(payload_bits)
    assert message[: Ft8CrcFrame.PAYLOAD_BITS] == payload_bits
    assert Ft8CrcFrame.verify(message)
    message[3] = not message[3]
    assert not Ft8CrcFrame.verify(message)
    with pytest.raises(InvalidArgumentError):
        Ft8CrcFrame.compute_crc(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Ft8CrcFrame.compute_crc([False] * 76)
    with pytest.raises(InvalidArgumentError):
        Ft8CrcFrame.append_crc([False] * 76)
    with pytest.raises(InvalidArgumentError):
        Ft8CrcFrame.verify(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Ft8CrcFrame.verify([False] * 90)


def test_ft8_ldpc_parity_known_vectors_and_validation() -> None:
    message = [(bit * 37) % 5 == 0 for bit in range(Ft8Ldpc.MESSAGE_BITS)]
    parity = Ft8Ldpc.parity_bits(message)
    assert len(parity) == Ft8Ldpc.PARITY_BITS
    assert _pack_bools(parity) == bytes([0x0A, 0xD6, 0xC3, 0x50, 0x87, 0x6A, 0xB6, 0xCF, 0x10, 0x75, 0xE0])
    codeword = Ft8Ldpc.encode(message)
    assert len(codeword) == Ft8Ldpc.CODEWORD_BITS
    assert codeword[: Ft8Ldpc.MESSAGE_BITS] == message
    assert codeword[Ft8Ldpc.MESSAGE_BITS :] == parity
    assert Ft8Ldpc.verify(codeword)
    codeword[173] = not codeword[173]
    assert not Ft8Ldpc.verify(codeword)
    all_zero = [False] * Ft8Ldpc.MESSAGE_BITS
    zero_codeword = Ft8Ldpc.encode(all_zero)
    assert Ft8Ldpc.verify(zero_codeword)
    assert not any(Ft8Ldpc.parity_bits(all_zero))
    with pytest.raises(InvalidArgumentError):
        Ft8Ldpc.parity_bits(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Ft8Ldpc.parity_bits([False] * 90)
    with pytest.raises(InvalidArgumentError):
        Ft8Ldpc.encode([False] * 92)
    with pytest.raises(InvalidArgumentError):
        Ft8Ldpc.verify(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        Ft8Ldpc.verify([False] * 173)

    payload = _published_cq_payload()
    codeword = Ft8Ldpc.encode(Ft8CrcFrame.append_crc(payload))
    assert Ft8Ldpc.verify(codeword)
    parity = codeword[Ft8Ldpc.MESSAGE_BITS :]
    assert _pack_bools(parity) == bytes([0xA8, 0x24, 0x6F, 0x0F, 0x03, 0xA5, 0xBE, 0x9A, 0x42, 0x94, 0xC0])
    chain_payload = [(bit * 13) % 7 == 0 for bit in range(Ft8CrcFrame.PAYLOAD_BITS)]
    message = Ft8CrcFrame.append_crc(chain_payload)
    assert Ft8Ldpc.verify(Ft8Ldpc.encode(message))
    assert Ft8CrcFrame.verify(message)


def test_xor_fountain_codec_partial_decode_and_hint_errors() -> None:
    data = bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    symbols = XorFountainCodec.encode(data, 4, 4, 7)
    decoder = FountainDecoder(3, 4)
    assert decoder.block_count == 3
    assert decoder.block_size == 4
    assert not decoder.is_complete
    assert decoder.add_symbol(symbols[0])
    assert decoder.add_symbol(symbols[1])
    partial = decoder.decode_partial()
    assert len(partial) == 3
    assert partial[0] == symbols[0].data
    assert partial[1] == symbols[1].data
    assert partial[2] is None
    assert decoder.add_symbol(symbols[2])
    complete = decoder.decode_partial()
    assert all(block is not None for block in complete)
    assert decoder.decode(len(data)) == data
    with pytest.raises(InvalidArgumentError):
        FountainHint(0, len(data), 10, 1)
    with pytest.raises(InvalidArgumentError):
        FountainHint(4, 0, 10, 1)
    with pytest.raises(InvalidArgumentError):
        FountainHint(4, len(data), 2, 1)


def test_xor_fountain_codec_systematic_lt_and_validation() -> None:
    data = bytes((index * 31 + 7) & 0xFF for index in range(1000))
    block_size = 64
    block_count = (len(data) + block_size - 1) // block_size
    symbols = XorFountainCodec.encode(data, block_size, block_count * 5, 12345)
    assert len(symbols) == block_count * 5
    systematic = FountainDecoder(block_count, block_size)
    for index in range(block_count):
        assert systematic.add_symbol(symbols[index])
    assert systematic.is_complete
    assert systematic.rank == block_count
    assert systematic.decode(len(data)) == data
    lt = FountainDecoder(block_count, block_size)
    for index in range(block_count, len(symbols)):
        lt.add_symbol(symbols[index])
    assert lt.is_complete
    assert lt.decode(len(data)) == data
    subset = XorFountainCodec.subset_for_symbol(block_count, 9999)
    assert 1 <= sum(subset) <= block_count
    assert XorFountainCodec.subset_for_symbol(3, 1) == [False, True, False]
    for symbol in symbols:
        if symbol.seed < 0:
            raise AssertionError("symbol seeds must be non-negative")
    duplicate_decoder = FountainDecoder(2, 4)
    small_symbols = XorFountainCodec.encode(bytes([1, 2, 3, 4, 5]), 4, 4, 7)
    assert duplicate_decoder.add_symbol(small_symbols[0])
    rank = duplicate_decoder.rank
    assert not duplicate_decoder.add_symbol(small_symbols[0])
    assert duplicate_decoder.rank == rank
    with pytest.raises(InvalidArgumentError):
        XorFountainCodec.encode(None, 8, 2, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        XorFountainCodec.encode(b"", 8, 2, 1)
    with pytest.raises(InvalidArgumentError):
        XorFountainCodec.encode(data, 0, 2, 1)
    with pytest.raises(InvalidArgumentError):
        XorFountainCodec.encode(data, block_size, block_count - 1, 1)
    with pytest.raises(InvalidArgumentError):
        XorFountainCodec.subset_for_symbol(0, 1)
    with pytest.raises(InvalidArgumentError):
        FountainDecoder(0, 4)
    with pytest.raises(InvalidArgumentError):
        FountainDecoder(1, 0)
    with pytest.raises(InvalidArgumentError):
        FountainSymbol(0, None)  # type: ignore[arg-type]
    incomplete = FountainDecoder(2, 4)
    with pytest.raises(InvalidStateError):
        incomplete.decode()
    with pytest.raises(InvalidArgumentError):
        incomplete.add_symbol(None)  # type: ignore[arg-type]
    with pytest.raises(InvalidArgumentError):
        incomplete.add_symbol(FountainSymbol(0, b"\x00\x00\x00"))
    with pytest.raises(InvalidArgumentError):
        FountainDecoder(1, 2).decode(3)
    conflicting = FountainDecoder(1, 2)
    assert conflicting.add_symbol(FountainSymbol(0, b"\x01\x02"))
    with pytest.raises(InvalidArgumentError):
        conflicting.add_symbol(FountainSymbol(5, b"\x03\x04"))
    with pytest.raises(InvalidArgumentError):
        conflicting.decode(-1)


def test_xor_fountain_codec_erasure_recovery_and_stream_codec() -> None:
    data = bytes((index * 17 + 11) & 0xFF for index in range(1500))
    block_size = 48
    block_count = (len(data) + block_size - 1) // block_size
    symbols = XorFountainCodec.encode(data, block_size, block_count * 8, 0xCAFEBABE)
    decoder = FountainDecoder(block_count, block_size)
    for index, symbol in enumerate(symbols):
        if index % 10 < 3:
            continue
        decoder.add_symbol(symbol)
    assert decoder.is_complete
    assert decoder.rank == block_count
    assert decoder.decode(len(data)) == data

    rng = random.Random(0x5EED)
    symbols = XorFountainCodec.encode(data, block_size, block_count * 8, 12345)
    randomized = FountainDecoder(block_count, block_size)
    for symbol in symbols:
        if rng.randrange(10) < 5:
            continue
        randomized.add_symbol(symbol)
    assert randomized.is_complete
    assert randomized.decode_with_length(len(data)) == data

    stream_data = bytes((index * 31 + 7) & 0xFF for index in range(1500))
    hint = FountainHint(64, len(stream_data), 25 * 5, 12345)
    codec = FountainStreamCodec()
    output = ByteArrayBitOutputStream()
    codec.encode_to(
        output,
        ByteArrayBitInputStream(stream_data),
        hint,
    )
    encoded = output.to_bytes()
    assert encoded[:8] == b"DCPFOUNT"
    assert encoded[8] == 1
    decoded_output = ByteArrayBitOutputStream()
    codec.decode_from(
        ByteArrayBitInputStream(encoded),
        decoded_output,
        hint,
    )
    assert decoded_output.to_bytes() == stream_data
    bad_magic = bytearray(encoded)
    bad_magic[0] = ord("X")
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(
            ByteArrayBitInputStream(bytes(bad_magic)),
            ByteArrayBitOutputStream(),
            hint,
        )
    bad_version = bytearray(encoded)
    bad_version[8] = 2
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(
            ByteArrayBitInputStream(bytes(bad_version)),
            ByteArrayBitOutputStream(),
            hint,
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            None,  # type: ignore[arg-type]
            ByteArrayBitInputStream(stream_data),
            hint,
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            ByteArrayBitOutputStream(),
            None,  # type: ignore[arg-type]
            hint,
        )
    with pytest.raises(InvalidArgumentError):
        codec.encode_to(
            ByteArrayBitOutputStream(),
            ByteArrayBitInputStream(stream_data),
            None,  # type: ignore[arg-type]
        )
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(
            None,  # type: ignore[arg-type]
            ByteArrayBitOutputStream(),
            hint,
        )
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(
            ByteArrayBitInputStream(encoded),
            None,  # type: ignore[arg-type]
            hint,
        )
    with pytest.raises(InvalidArgumentError):
        codec.decode_from(
            ByteArrayBitInputStream(encoded),
            ByteArrayBitOutputStream(),
            None,  # type: ignore[arg-type]
        )
