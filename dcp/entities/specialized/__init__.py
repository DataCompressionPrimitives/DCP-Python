"""Specialized codecs and image, event, motion and simulation primitives."""

from __future__ import annotations

from dcp.entities.specialized import background_value_finder as BackgroundValueFinder
from dcp.entities.specialized import color_format_convertor as ColorFormatConvertor
from dcp.entities.specialized import content_defined_chunker as ContentDefinedChunker
from dcp.entities.specialized import event_camera_quadtree as EventCameraQuadtree
from dcp.entities.specialized import intra_predictor as IntraPredictor
from dcp.entities.specialized import keyframe_decimator as KeyframeDecimator
from dcp.entities.specialized import loop_filter as LoopFilter
from dcp.entities.specialized import motion_predictor as MotionPredictor
from dcp.entities.specialized import predictive_filter as PredictiveFilter
from dcp.entities.specialized import quadtree as Quadtree
from dcp.entities.specialized import shape_binner as ShapeBinner
from dcp.entities.specialized import symplectic_integrator as SymplecticIntegrator
from dcp.entities.specialized import time_series_codec as TimeSeriesCodec
from dcp.entities.specialized import wave_generator as WaveGenerator
from dcp.entities.specialized import xor_rollback_delta as XorRollbackDelta
from dcp.entities.specialized.background_value_finder import (
    count_background,
    find_background_value,
    find_foreground_indices,
)
from dcp.entities.specialized.color_format_convertor import (
    rgb_to_grayscale,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)
from dcp.entities.specialized.content_defined_chunker import Chunk, chunk
from dcp.entities.specialized.event_camera_quadtree import Event
from dcp.entities.specialized.event_camera_quadtree import decode as decode_events
from dcp.entities.specialized.event_camera_quadtree import encode as encode_events
from dcp.entities.specialized.intra_predictor import Mode as IntraPredictorMode
from dcp.entities.specialized.intra_predictor import predict as intra_predict
from dcp.entities.specialized.keyframe_decimator import reconstruct as reconstruct_keyframes
from dcp.entities.specialized.keyframe_decimator import select_keyframes
from dcp.entities.specialized.loop_filter import deblock
from dcp.entities.specialized.motion_predictor import (
    find_best_translation,
)
from dcp.entities.specialized.motion_predictor import predict as motion_predict
from dcp.entities.specialized.motion_predictor import reconstruct as motion_reconstruct
from dcp.entities.specialized.motion_predictor import residual as motion_residual
from dcp.entities.specialized.perceptual_weights import PerceptualWeights
from dcp.entities.specialized.predictive_filter import Filter as PredictiveFilterMode
from dcp.entities.specialized.predictive_filter import decode as predictive_decode
from dcp.entities.specialized.predictive_filter import encode as predictive_encode
from dcp.entities.specialized.predictive_filter import paeth
from dcp.entities.specialized.predictive_filter import predict as predictive_predict
from dcp.entities.specialized.quadtree import Block, partition
from dcp.entities.specialized.rolling_hash import RollingHash
from dcp.entities.specialized.shape_binner import bin_values
from dcp.entities.specialized.symplectic_integrator import (
    Acceleration,
    AccelerationLike,
    simulate,
)
from dcp.entities.specialized.symplectic_integrator import Result as SymplecticIntegratorResult
from dcp.entities.specialized.time_series_codec import (
    delta_of_delta,
    inverse_delta_of_delta,
    read_delta_of_delta,
    read_xor_doubles,
    write_delta_of_delta,
    write_xor_doubles,
)
from dcp.entities.specialized.wave_generator import (
    generate_sine,
    generate_square,
    generate_triangle,
)
from dcp.entities.specialized.xor_rollback_delta import apply as apply_xor_delta
from dcp.entities.specialized.xor_rollback_delta import delta as xor_delta

__all__ = [
    "Acceleration",
    "AccelerationLike",
    "BackgroundValueFinder",
    "Block",
    "Chunk",
    "ColorFormatConvertor",
    "ContentDefinedChunker",
    "Event",
    "EventCameraQuadtree",
    "IntraPredictor",
    "IntraPredictorMode",
    "KeyframeDecimator",
    "LoopFilter",
    "MotionPredictor",
    "PerceptualWeights",
    "PredictiveFilter",
    "PredictiveFilterMode",
    "Quadtree",
    "RollingHash",
    "ShapeBinner",
    "SymplecticIntegrator",
    "SymplecticIntegratorResult",
    "TimeSeriesCodec",
    "WaveGenerator",
    "XorRollbackDelta",
    "apply_xor_delta",
    "bin_values",
    "chunk",
    "count_background",
    "deblock",
    "decode_events",
    "delta_of_delta",
    "encode_events",
    "find_background_value",
    "find_best_translation",
    "find_foreground_indices",
    "generate_sine",
    "generate_square",
    "generate_triangle",
    "intra_predict",
    "inverse_delta_of_delta",
    "motion_predict",
    "motion_reconstruct",
    "motion_residual",
    "paeth",
    "partition",
    "predictive_decode",
    "predictive_encode",
    "predictive_predict",
    "read_delta_of_delta",
    "read_xor_doubles",
    "reconstruct_keyframes",
    "rgb_to_grayscale",
    "rgb_to_ycbcr",
    "select_keyframes",
    "simulate",
    "write_delta_of_delta",
    "write_xor_doubles",
    "xor_delta",
    "ycbcr_to_rgb",
]
