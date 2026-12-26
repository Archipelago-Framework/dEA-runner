"""Run state shared by the queue and stream reader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from orchestrator.config import RunConfig

QUEUED, RUNNING, FINISHED, FAILED, CANCELLED = "queued", "running", "finished", "failed", "cancelled"


class Conflict(Exception):
    """The run id is taken (409)."""


class BrokerUnavailable(Exception):
    """Redis cannot be reached, so the request cannot be answered safely (503)."""


@dataclass
class Run:
    """What the service knows about one run."""

    run_id: str
    request: str
    num_islands: int
    config: RunConfig | None = None
    state: str = QUEUED
    error: str | None = None
    container: Any | None = None
    started_at: float | None = None
    cancel_requested: bool = False
    last_signal: float = 0.0

    def view(self) -> dict[str, Any]:
        """The run object every endpoint answers with."""
        return {"run_id": self.run_id, "state": self.state, "error": self.error}
