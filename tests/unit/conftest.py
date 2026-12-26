from __future__ import annotations

import numpy as np
import pytest

from algorithms.base import IslandContext
from archipelago_logging import EventLogger, GenomePolicy
from benchmarks.registry import create_problem

from ..log_reader import CallbackSink, new_run_id


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260902)


@pytest.fixture
def captured_lines() -> list[str]:
    return []


@pytest.fixture
def logger(captured_lines: list[str]) -> EventLogger:
    return EventLogger(new_run_id(), "island:0", CallbackSink(captured_lines.append), island_id=0)


@pytest.fixture
def make_context(logger: EventLogger):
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
