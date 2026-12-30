"""Streaming bit and byte input/output abstractions."""

from dcp.io.bit_input_stream import BitInputStream
from dcp.io.bit_output_stream import BitOutputStream, BytesLike
from dcp.io.bit_stream_metrics import BitStreamMetrics

__all__ = ["BitInputStream", "BitOutputStream", "BitStreamMetrics", "BytesLike"]
