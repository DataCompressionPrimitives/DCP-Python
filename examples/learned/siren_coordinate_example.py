"""Small quantized SIREN-style coordinate network trained with deterministic gradient descent."""

from __future__ import annotations

import math
from dataclasses import dataclass

_HIDDEN = 16
_EPOCHS = 1500
_LEARNING_RATE = 0.05
_TRAIN_SAMPLES = 65


@dataclass(frozen=True)
class Model:
    """Byte-quantized trained coordinate model."""

    input_weights: bytes
    input_biases: bytes
    output_weights: bytes
    initial_loss: float
    final_loss: float

    def evaluate(self, x: float) -> float:
        """Evaluate the quantized sinusoidal network at coordinate ``x``."""

        total = 0.0
        for neuron in range(_HIDDEN):
            total += _dequantize(self.output_weights[neuron]) * math.sin(
                _dequantize(self.input_weights[neuron]) * x + _dequantize(self.input_biases[neuron])
            )
        return total

    @property
    def parameter_count(self) -> int:
        return len(self.input_weights) + len(self.input_biases) + len(self.output_weights)


@dataclass(frozen=True)
class SirenSummary:
    """Summary of training and querying the SIREN coordinate model."""

    parameters: int
    initial_loss: float
    final_loss: float
    sample: float
    target: float


def _loss(
    input_weights: list[float],
    input_biases: list[float],
    output_weights: list[float],
    inputs: list[float],
    targets: list[float],
) -> float:
    loss = 0.0
    for sample in range(len(inputs)):
        prediction = 0.0
        for neuron in range(_HIDDEN):
            prediction += output_weights[neuron] * math.sin(
                input_weights[neuron] * inputs[sample] + input_biases[neuron]
            )
        error = prediction - targets[sample]
        loss += error * error
    return loss / len(inputs)


def _quantize(value: float) -> int:
    clamped = max(-1.5, min(1.5, value))
    rounded = math.floor((clamped + 1.5) / 3.0 * 255.0 - 128.0 + 0.5)
    return rounded & 0xFF


def _dequantize(value: int) -> float:
    return (((value & 0xFF) + 128.0) / 255.0) * 3.0 - 1.5


def train() -> Model:
    """Train the sinusoidal coordinate network and return its quantized model."""

    input_weights: list[float] = []
    input_biases: list[float] = []
    output_weights: list[float] = []
    for neuron in range(_HIDDEN):
        input_weights.append(math.pi * (1.0 + (neuron % 4) * 0.5))
        input_biases.append(math.sin(neuron * 1.7) * 0.5)
        output_weights.append(math.cos(neuron * 0.9) / _HIDDEN)
    inputs: list[float] = []
    targets: list[float] = []
    for sample in range(_TRAIN_SAMPLES):
        value = -1.0 + 2.0 * sample / (_TRAIN_SAMPLES - 1)
        inputs.append(value)
        targets.append(math.sin(math.pi * value))
    initial_loss = _loss(input_weights, input_biases, output_weights, inputs, targets)
    input_gradient = [0.0] * _HIDDEN
    bias_gradient = [0.0] * _HIDDEN
    output_gradient = [0.0] * _HIDDEN
    for _epoch in range(_EPOCHS):
        for neuron in range(_HIDDEN):
            input_gradient[neuron] = 0.0
            bias_gradient[neuron] = 0.0
            output_gradient[neuron] = 0.0
        for sample in range(_TRAIN_SAMPLES):
            x = inputs[sample]
            prediction = 0.0
            activations = [0.0] * _HIDDEN
            for neuron in range(_HIDDEN):
                pre_activation = input_weights[neuron] * x + input_biases[neuron]
                activations[neuron] = math.sin(pre_activation)
                prediction += output_weights[neuron] * activations[neuron]
            error = prediction - targets[sample]
            for neuron in range(_HIDDEN):
                output_gradient[neuron] += error * activations[neuron]
                derivative = output_weights[neuron] * math.cos(input_weights[neuron] * x + input_biases[neuron])
                input_gradient[neuron] += error * derivative * x
                bias_gradient[neuron] += error * derivative
        scale = _LEARNING_RATE / _TRAIN_SAMPLES
        for neuron in range(_HIDDEN):
            output_weights[neuron] -= scale * output_gradient[neuron]
            input_weights[neuron] -= scale * input_gradient[neuron]
            input_biases[neuron] -= scale * bias_gradient[neuron]
    final_loss = _loss(input_weights, input_biases, output_weights, inputs, targets)
    quantized_input_weights = bytes(_quantize(value) for value in input_weights)
    quantized_input_biases = bytes(_quantize(value) for value in input_biases)
    quantized_output_weights = bytes(_quantize(value) for value in output_weights)
    return Model(
        input_weights=quantized_input_weights,
        input_biases=quantized_input_biases,
        output_weights=quantized_output_weights,
        initial_loss=initial_loss,
        final_loss=final_loss,
    )


def run() -> SirenSummary:
    """Train the SIREN coordinate model and summarize a sample evaluation."""

    model = train()
    sample = model.evaluate(0.25)
    target = math.sin(math.pi * 0.25)
    return SirenSummary(
        parameters=model.parameter_count,
        initial_loss=model.initial_loss,
        final_loss=model.final_loss,
        sample=sample,
        target=target,
    )


__all__ = ["Model", "SirenSummary", "run", "train"]
