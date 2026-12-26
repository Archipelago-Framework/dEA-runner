"""Seeded algorithms and in-memory logging for unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms.base import IslandContext
from archipelago_logging import CallbackSink, EventLogger, GenomePolicy, new_run_id
from benchmarks.registry import create_problem


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded generator, so a failing test fails the same way twice."""
    return np.random.default_rng(20260902)


@pytest.fixture
def captured_lines() -> list[str]:
    return []


@pytest.fixture
def logger(captured_lines: list[str]) -> EventLogger:
    """An EventLogger writing into a list, for asserting on exact emitted bytes."""
    return EventLogger(new_run_id(), "island:0", CallbackSink(captured_lines.append), island_id=0)


@pytest.fixture
def make_context(logger: EventLogger):
    """Factory building an :class:`IslandContext` for a named benchmark."""

    def _make(benchmark: str, params: dict | None = None, seed: int = 7) -> IslandContext:
        problem = create_problem(benchmark, params or {})
        return IslandContext(
            island_id=0,
            problem=problem,
            rng=np.random.default_rng(seed),
            logger=logger,
            genome_policy=GenomePolicy(),
            genome_encoding=None,
        )

    return _make
