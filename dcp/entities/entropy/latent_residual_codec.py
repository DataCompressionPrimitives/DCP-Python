"""Minimal VAE-style latent residual codec with pluggable entropy models."""

from __future__ import annotations

import math
from typing import List, Sequence, Union, cast

from dcp.entities.entropy.arithmetic_coding_engine import ArithmeticCodingEngine
from dcp.entities.entropy.laplace_latent_entropy_model import LaplaceLatentEntropyModel
from dcp.entities.entropy.latent_entropy_model import LatentEntropyModel
from dcp.entities.entropy.latent_hyperprior import LatentHyperprior, read_double, write_double
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.util import read_unsigned_long, write_unsigned_long, zigzag_decode, zigzag_encode


class LatentResidualCodec:
    """Quantizes, zigzag-maps and arithmetic codes latent residuals."""

    DEFAULT_ALPHABET_SIZE = 256
    WEIGHT_SCALE = 1024.0
    _MAXIMUM_RESIDUAL_COUNT = (1 << 31) - 1
    _MAXIMUM_WEIGHT_TOTAL = 1 << 40
    _MISSING = object()

    @staticmethod
    def quantize_residuals(
        latents: Sequence[float] | None,
        predictions: Sequence[float] | None,
        step_size: float,
    ) -> List[int]:
        """Compute prediction residuals and uniformly quantize them."""

        if latents is None or predictions is None or len(latents) != len(predictions):
            raise InvalidArgumentError("Latents and predictions must have equal length.")
        residuals = [latents[index] - predictions[index] for index in range(len(latents))]
        return LatentResidualCodec._quantize_values(residuals, step_size)

    @staticmethod
    def reconstruct(
        residuals: Sequence[int] | None,
        predictions: Sequence[float] | None,
        step_size: float,
    ) -> List[float]:
        """Dequantize residuals and add them back to predictions."""

        if residuals is None or predictions is None or len(residuals) != len(predictions):
            raise InvalidArgumentError("Residuals and predictions must have equal length.")
        dequantized = LatentResidualCodec._dequantize_values(residuals, step_size)
        return [predictions[index] + dequantized[index] for index in range(len(residuals))]

    @staticmethod
    def _validate_step_size(step_size: float) -> None:
        if not (step_size > 0.0) or math.isinf(step_size):
            raise InvalidArgumentError("Step size must be positive and finite.")

    @staticmethod
    def _java_round(value: float) -> int:
        if math.isnan(value):
            return 0
        if value >= 9223372036854775808.0:
            return (1 << 63) - 1
        if value <= -9223372036854775808.0:
            return -(1 << 63)
        return math.floor(value + 0.5)

    @staticmethod
    def _quantize_values(values: Sequence[float], step_size: float) -> List[int]:
        LatentResidualCodec._validate_step_size(step_size)
        result: List[int] = []
        for value in values:
            if math.isnan(value) or math.isinf(value):
                raise InvalidArgumentError(f"Value must be finite: {value}")
            quantized = LatentResidualCodec._java_round(value / step_size)
            if quantized < -(1 << 31) or quantized > (1 << 31) - 1:
                raise InvalidArgumentError(f"Quantized value out of range: {quantized}")
            result.append(quantized)
        return result

    @staticmethod
    def _dequantize_values(values: Sequence[int], step_size: float) -> List[float]:
        LatentResidualCodec._validate_step_size(step_size)
        return [value * step_size for value in values]

    @staticmethod
    def write_to(
        output: BitOutputStream,
        latents: Sequence[float],
        predictions: Sequence[float],
        step_size: float,
        model: Union[LatentHyperprior, LatentEntropyModel, None],
    ) -> None:
        """Write a latent residual stream with hyperprior or explicit model."""

        if model is None:
            raise InvalidArgumentError("Model must not be null.")
        LatentResidualCodec._validate_step_size(step_size)
        residuals = LatentResidualCodec.quantize_residuals(latents, predictions, step_size)
        write_double(output, step_size)
        if isinstance(model, LatentHyperprior):
            model.write_to(output)
            entropy_model: LatentEntropyModel = LaplaceLatentEntropyModel(
                LatentResidualCodec.DEFAULT_ALPHABET_SIZE, model
            )
        else:
            entropy_model = model
        LatentResidualCodec.write_residuals(output, residuals, entropy_model)

    @staticmethod
    def write_to_with_hyperprior(
        output: BitOutputStream,
        latents: Sequence[float],
        predictions: Sequence[float],
        step_size: float,
        hyperprior: LatentHyperprior,
    ) -> None:
        LatentResidualCodec.write_to(output, latents, predictions, step_size, hyperprior)

    @staticmethod
    def write_to_with_model(
        output: BitOutputStream,
        latents: Sequence[float],
        predictions: Sequence[float],
        step_size: float,
        model: LatentEntropyModel,
    ) -> None:
        LatentResidualCodec.write_to(output, latents, predictions, step_size, model)

    @staticmethod
    def read_from(
        input_stream: BitInputStream,
        predictions: Sequence[float] | None,
        model: Union[LatentEntropyModel, None, object] = _MISSING,
    ) -> List[float]:
        """Read a latent residual stream and reconstruct predicted values."""

        if predictions is None:
            if model is LatentResidualCodec._MISSING:
                raise InvalidArgumentError("Predictions must not be null.")
            raise InvalidArgumentError("Predictions and model must not be null.")
        step_size = read_double(input_stream)
        if model is LatentResidualCodec._MISSING:
            hyperprior = LatentHyperprior.read_from(input_stream)
            entropy_model: LatentEntropyModel = LaplaceLatentEntropyModel(
                LatentResidualCodec.DEFAULT_ALPHABET_SIZE, hyperprior
            )
        else:
            if model is None:
                raise InvalidArgumentError("Predictions and model must not be null.")
            entropy_model = cast(LatentEntropyModel, model)
        return LatentResidualCodec._read_predicted(input_stream, predictions, step_size, entropy_model)

    @staticmethod
    def read_from_with_model(
        input_stream: BitInputStream,
        predictions: Sequence[float] | None,
        model: LatentEntropyModel | None,
    ) -> List[float]:
        return LatentResidualCodec.read_from(input_stream, predictions, model)

    @staticmethod
    def _read_predicted(
        input_stream: BitInputStream,
        predictions: Sequence[float],
        step_size: float,
        model: LatentEntropyModel,
    ) -> List[float]:
        residuals = LatentResidualCodec.read_residuals(input_stream, model)
        if len(residuals) != len(predictions):
            raise InvalidArgumentError("Latent residual count does not match predictions.")
        return LatentResidualCodec.reconstruct(residuals, predictions, step_size)

    @staticmethod
    def write_residuals(
        output: BitOutputStream,
        residuals: Sequence[int] | None,
        model: LatentEntropyModel | None,
    ) -> None:
        """Arithmetic-code a sequence of signed residuals."""

        if residuals is None or model is None:
            raise InvalidArgumentError("Residuals and model must not be null.")
        weights = LatentResidualCodec._normalized_weights(model)
        total = sum(weights)
        write_unsigned_long(output, len(residuals), 32)
        encoder = ArithmeticCodingEngine.Encoder(output)
        for residual in residuals:
            symbol = zigzag_encode(residual, 32)
            if symbol < 0 or symbol >= len(weights):
                raise InvalidArgumentError(f"Latent residual outside model alphabet: {residual}")
            cumulative = sum(weights[:symbol])
            encoder.encode(cumulative, cumulative + weights[symbol], total)
        encoder.finish()
        write_unsigned_long(output, 0, 32)

    @staticmethod
    def read_residuals(
        input_stream: BitInputStream,
        model: LatentEntropyModel | None,
    ) -> List[int]:
        """Decode arithmetic-coded signed residuals."""

        if model is None:
            raise InvalidArgumentError("Model must not be null.")
        count_long = read_unsigned_long(input_stream, 32)
        if count_long < 0 or count_long > LatentResidualCodec._MAXIMUM_RESIDUAL_COUNT:
            raise InvalidArgumentError(f"Latent count out of range: {count_long}")
        count = int(count_long)
        residuals: List[int] = []
        if count == 0:
            return residuals
        weights = LatentResidualCodec._normalized_weights(model)
        total = sum(weights)
        decoder = ArithmeticCodingEngine.Decoder(input_stream)
        for _ in range(count):
            value = decoder.value(total)
            cumulative = 0
            symbol = -1
            for candidate in range(len(weights)):
                next_value = cumulative + weights[candidate]
                if value < next_value:
                    symbol = candidate
                    decoder.update(cumulative, next_value, total)
                    break
                cumulative = next_value
            if symbol < 0:
                raise InvalidArgumentError("Latent entropy model failed to decode symbol.")
            residuals.append(zigzag_decode(symbol, 32))
        return residuals

    @staticmethod
    def _normalized_weights(model: LatentEntropyModel) -> List[int]:
        alphabet_size = model.alphabet_size
        if alphabet_size < 1 or alphabet_size > (1 << 16):
            raise InvalidArgumentError(f"Unsupported latent alphabet size: {alphabet_size}")
        weights: List[int] = []
        total = 0
        for symbol in range(alphabet_size):
            probability = model.probability(symbol)
            if math.isnan(probability) or math.isinf(probability) or probability < 0.0:
                raise InvalidArgumentError(f"Invalid latent probability for symbol: {symbol}")
            weight = max(1, LatentResidualCodec._java_round(probability * LatentResidualCodec.WEIGHT_SCALE))
            weights.append(weight)
            total += weight
        if total <= 0 or total > LatentResidualCodec._MAXIMUM_WEIGHT_TOTAL:
            raise InvalidArgumentError("Latent model total weight out of range.")
        return weights
