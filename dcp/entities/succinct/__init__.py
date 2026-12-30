"""Succinct rank/select structures, wavelet trees and compressed queries."""

from dcp.entities.succinct.compressed_query_support import CompressedQuerySupport
from dcp.entities.succinct.rank_select_bit_vector import RankSelectBitVector
from dcp.entities.succinct.wavelet_tree import WaveletTree

__all__ = ["CompressedQuerySupport", "RankSelectBitVector", "WaveletTree"]
