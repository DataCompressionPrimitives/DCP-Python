"""Least-squares polynomial fitting and evaluation."""

from __future__ import annotations

from typing import Sequence

from dcp.entities.lossy._codec_support import (
    read_doubles,
    read_int,
    write_doubles,
    write_int,
)
from dcp.entities.lossy._numeric import java_pow
from dcp.entities.lossy.regression_transformer import RegressionTransformer
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream


class PolynomialEquationQuantizer:
    """Fit a polynomial of a chosen degree to a signal using least squares."""

    @staticmethod
    def write_to(output: BitOutputStream, values: Sequence[float], degree: int) -> None:
        if values is None:
            raise InvalidArgumentError("Values must not be null.")
        if degree < 0 or degree > 8:
            raise InvalidArgumentError(f"Degree must be 0-8: {degree}")
        if degree == 1:
            coefficients = RegressionTransformer.fit_linear(values)
        else:
            dimension = degree + 1
            matrix = [[0.0] * (dimension + 1) for _ in range(dimension)]
            for row in range(dimension):
                for column in range(dimension):
                    total = 0.0
                    for index in range(len(values)):
                        total += java_pow(float(index), row + column)
                    matrix[row][column] = total
                rhs = 0.0
                for index, value in enumerate(values):
                    rhs += value * java_pow(float(index), row)
                matrix[row][dimension] = rhs
            coefficients = PolynomialEquationQuantizer._solve(matrix)
        write_int(output, len(values))
        write_int(output, degree)
        write_doubles(output, coefficients)

    @staticmethod
    def _solve(augmented: Sequence[Sequence[float]]) -> list[float]:
        dimension = len(augmented)
        matrix = [list(augmented[row]) for row in range(dimension)]
        for column in range(dimension):
            pivot = column
            for row in range(column + 1, dimension):
                if abs(matrix[row][column]) > abs(matrix[pivot][column]):
                    pivot = row
            if abs(matrix[pivot][column]) < 1e-12:
                continue
            matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
            divisor = matrix[column][column]
            for entry in range(column, dimension + 1):
                matrix[column][entry] /= divisor
            for row in range(dimension):
                if row == column:
                    continue
                factor = matrix[row][column]
                if factor == 0.0:
                    continue
                for entry in range(column, dimension + 1):
                    matrix[row][entry] -= factor * matrix[column][entry]
        return [matrix[index][dimension] for index in range(dimension)]

    @staticmethod
    def read_from(input_stream: BitInputStream) -> list[float]:
        count = read_int(input_stream)
        degree = read_int(input_stream)
        coefficients = read_doubles(input_stream)
        if count < 0 or degree < 0 or degree > 8 or len(coefficients) != degree + 1:
            raise InvalidArgumentError("Invalid polynomial header.")
        result: list[float] = []
        for index in range(count):
            value = 0.0
            power = 1.0
            for coefficient in coefficients:
                value += coefficient * power
                power *= index
            result.append(value)
        return result
