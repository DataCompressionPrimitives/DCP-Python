"""Graphics, 3D mesh, splat and event-camera examples."""

from examples.graphics.event_camera_morton_example import Result as EventCameraMortonResult
from examples.graphics.event_camera_morton_example import run as run_event_camera_morton
from examples.graphics.teapot_graph_compression_example import (
    Result as TeapotGraphCompressionResult,
)
from examples.graphics.teapot_graph_compression_example import decode as decode_graph
from examples.graphics.teapot_graph_compression_example import encode as encode_graph
from examples.graphics.teapot_graph_compression_example import (
    run as run_teapot_graph_compression,
)
from examples.graphics.teapot_mesh_compression_example import (
    Statistics as TeapotMeshStatistics,
)
from examples.graphics.teapot_mesh_compression_example import (
    run as run_teapot_mesh_compression,
)
from examples.graphics.teapot_obj import Mesh, TeapotObj
from examples.graphics.teapot_splat_fountain_example import PointSet
from examples.graphics.teapot_splat_fountain_example import (
    Result as TeapotSplatFountainResult,
)
from examples.graphics.teapot_splat_fountain_example import (
    run as run_teapot_splat_fountain,
)
from examples.graphics.teapot_splat_lod_example import Result as TeapotSplatLodResult
from examples.graphics.teapot_splat_lod_example import load_splats
from examples.graphics.teapot_splat_lod_example import run as run_teapot_splat_lod

__all__ = [
    "EventCameraMortonResult",
    "Mesh",
    "PointSet",
    "TeapotGraphCompressionResult",
    "TeapotMeshStatistics",
    "TeapotObj",
    "TeapotSplatFountainResult",
    "TeapotSplatLodResult",
    "decode_graph",
    "encode_graph",
    "load_splats",
    "run_event_camera_morton",
    "run_teapot_graph_compression",
    "run_teapot_mesh_compression",
    "run_teapot_splat_fountain",
    "run_teapot_splat_lod",
]
