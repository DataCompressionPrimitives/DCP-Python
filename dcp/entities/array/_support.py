"""Prototype-driven decoding helpers shared by container types."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TypeVar, cast

from dcp.entities.bit import BitStreamSerializable
from dcp.errors import InvalidArgumentError
from dcp.io import BitInputStream

T = TypeVar("T", bound=BitStreamSerializable)


def read_like(prototype: T, stream: BitInputStream) -> T:
    """Read one value using the prototype's serialization configuration."""

    prototype_type = type(prototype)
    static_attribute = inspect.getattr_static(prototype_type, "read_from", None)
    if static_attribute is None:
        raise InvalidArgumentError("Prototype must define read_from.")

    if isinstance(static_attribute, classmethod):
        class_reader = cast(Callable[..., object], getattr(prototype_type, "read_from"))
        parameters = list(inspect.signature(class_reader).parameters.values())
        arguments: list[object] = [stream]
        for parameter in parameters[1:]:
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if hasattr(prototype, parameter.name):
                arguments.append(getattr(prototype, parameter.name))
            elif parameter.default is not inspect.Parameter.empty:
                continue
            else:
                raise InvalidArgumentError(f"Prototype is missing reader parameter: {parameter.name}")
        return cast(T, class_reader(*arguments))

    if isinstance(static_attribute, staticmethod):
        static_reader = cast(Callable[..., object], getattr(prototype_type, "read_from"))
        return cast(T, static_reader(stream))

    instance_reader = cast(Callable[..., object], getattr(prototype, "read_from"))
    return cast(T, instance_reader(stream))


__all__ = ["read_like"]
