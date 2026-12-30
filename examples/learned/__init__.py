"""Learned compression examples."""

from examples.learned.siren_coordinate_example import Model, SirenSummary, run, train
from examples.learned.tensor_train_coordinate_example import TensorTrainResult
from examples.learned.tensor_train_coordinate_example import run as run_tensor_train

__all__ = [
    "Model",
    "SirenSummary",
    "TensorTrainResult",
    "run",
    "run_tensor_train",
    "train",
]
