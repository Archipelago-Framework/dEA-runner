from __future__ import annotations

import inspect
from typing import Any

from benchmarks.base import Domain

from .base import Algorithm, IslandContext
from .de import DifferentialEvolution
from .es import EvolutionStrategy
from .ga import GeneticAlgorithm
from .gp import GeneticProgramming
from .pso import ParticleSwarmOptimization


class AlgorithmNotFound(KeyError, ValueError):
    pass


class IncompatibleAlgorithm(ValueError):
    pass


_REGISTRY: dict[str, type[Algorithm]] = {}


def register(algorithm_class_: type[Algorithm]) -> type[Algorithm]:
    key = algorithm_class_.name.lower()
    if key in _REGISTRY:
        raise ValueError(f"algorithm {key!r} is already registered")
    _REGISTRY[key] = algorithm_class_
    return algorithm_class_


def algorithm_class(name: str) -> type[Algorithm]:
    key = name.lower()
    if key not in _REGISTRY:
        raise AlgorithmNotFound(f"unknown algorithm {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[key]


def check_compatible(name: str, domain: Domain) -> None:
    cls = algorithm_class(name)
    if domain not in cls.supported_domains:
        raise IncompatibleAlgorithm(
            f"algorithm {name!r} cannot search the {domain.value!r} domain; it supports {sorted(d.value for d in cls.supported_domains)}"
        )


def accepted_parameters(name: str) -> set[str]:
    cls = algorithm_class(name)
    signature = inspect.signature(cls.__init__)
    return {
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) and parameter.name not in ("self", "ctx")
    }


def create_algorithm(name: str, ctx: IslandContext, params: dict[str, Any] | None = None) -> Algorithm:
    cls = algorithm_class(name)
    check_compatible(name, ctx.problem.domain)

    supplied = dict(params or {})
    accepted = accepted_parameters(name)
    unknown = sorted(set(supplied) - accepted)
    if unknown:
        raise TypeError(f"invalid algorithm_params for {name!r}: {unknown}; accepted: {sorted(accepted)}")
    return cls(ctx, **supplied)


register(GeneticAlgorithm)
register(DifferentialEvolution)
register(ParticleSwarmOptimization)
register(GeneticProgramming)
register(EvolutionStrategy)
