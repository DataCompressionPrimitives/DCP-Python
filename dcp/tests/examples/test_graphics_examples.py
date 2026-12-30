"""Tests for graphics DCP-Python examples and the public teapot fixture."""

from __future__ import annotations

import pytest

from dcp.errors import InvalidArgumentError
from examples.common import fixture_path
from examples.graphics import (
    event_camera_morton_example,
    teapot_graph_compression_example,
    teapot_mesh_compression_example,
    teapot_obj,
    teapot_splat_fountain_example,
    teapot_splat_lod_example,
)


def test_teapot_obj_loads_vertices_and_faces() -> None:
    fixture = fixture_path("public/model/teapot.obj")
    assert fixture.is_file()
    mesh = teapot_obj.TeapotObj.load()
    assert len(mesh.vertices) == 3644
    assert mesh.face_count == 6320
    assert len(mesh.faces) == 6320
    parsed = teapot_obj.TeapotObj.parse(fixture.read_text(encoding="utf-8"))
    assert len(parsed.vertices) == len(mesh.vertices)
    assert len(parsed.faces) == len(mesh.faces)
    assert parsed.face_count == mesh.face_count
    assert parsed.vertices[0] == mesh.vertices[0]
    assert parsed.faces[0] == mesh.faces[0]


def test_teapot_obj_rejects_malformed_records() -> None:
    with pytest.raises(InvalidArgumentError):
        teapot_obj.TeapotObj.parse(None)
    with pytest.raises(InvalidArgumentError):
        teapot_obj.TeapotObj.parse("v 1.0 2.0")
    with pytest.raises(InvalidArgumentError):
        teapot_obj.TeapotObj.parse("v 0 0 0\nf 2/1/1 1/1/1 1/1/1\n")


def test_event_camera_morton_coherence_and_quadtree_round_trip() -> None:
    result = event_camera_morton_example.run()
    assert result.event_count == 512
    assert result.block_count > 0
    assert result.morton_prefix_distance < result.temporal_prefix_distance
    assert result.encoded_bytes < result.raw_bytes
    assert result.round_trip


def test_teapot_mesh_morton_for_round_trip() -> None:
    statistics = teapot_mesh_compression_example.run()
    assert statistics.vertex_count > 100
    assert statistics.face_count > 100
    assert statistics.round_trip
    assert statistics.compressed_bytes < statistics.raw_bytes


def test_teapot_graph_morton_csr_round_trip_and_rejections() -> None:
    result = teapot_graph_compression_example.run()
    assert result.vertex_count > 100
    assert result.triangle_count > 100
    assert result.undirected_edge_count > 100
    assert result.round_trip
    assert result.compressed_bytes < result.raw_bytes
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.encode(None, 0)
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.encode([[1, 3], [0, 2]], 4)
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.encode([[1, 0], [0, 2]], 4)
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.decode(None)
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.decode(b"")
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.decode(bytes(4))
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.decode(bytes(20))
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.decode(b"BADMAGIC" + bytes(17))
    with pytest.raises(InvalidArgumentError):
        teapot_graph_compression_example.decode(teapot_graph_compression_example.MAGIC + bytes([2]) + bytes(16))


def test_teapot_graph_encode_decode_empty_graph() -> None:
    encoded = teapot_graph_compression_example.encode([], 0)
    assert teapot_graph_compression_example.decode(encoded) == []


def test_teapot_splat_lod_residuals_and_wavelet_atlas() -> None:
    result = teapot_splat_lod_example.run()
    assert result.splat_count > 100
    assert result.cluster_count > 0
    assert result.atlas_width > 0 and result.atlas_height > 0
    assert result.residuals_exact
    assert result.wavelet_error < 1.0e-3


def test_teapot_splat_fountain_progressive_reconstruction() -> None:
    result = teapot_splat_fountain_example.run()
    assert result.cluster_count == result.after_parents.point_count
    assert result.after_parents.refined_clusters == 0
    assert result.after_two_residuals.point_count > result.after_parents.point_count
    assert result.after_two_residuals.refined_clusters == 2
    assert result.splat_count == result.full_recovery.point_count
    assert result.full_recovery.max_abs_error == 0.0
    assert result.full_round_trip
