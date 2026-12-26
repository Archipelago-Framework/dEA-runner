"""Run and island lifecycle records and diagnostics."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import BaseEvent, DiagnosticLevel, IslandEvent


class RunStartEvent(BaseEvent):
    """First record of a run. Carries the fully resolved configuration."""

    type: Literal["run_start"] = "run_start"
    started_at: str = Field(description="Human-facing UTC ISO 8601 timestamp.")
    harness_version: str = Field(description="Version of the Runner that produced this record (the field keeps its historical name).")
    algorithm: str = Field(description="Registry name of the EA, e.g. 'de'.")
    benchmark: str = Field(description="Registry name of the problem, e.g. 'sphere'.")
    num_islands: int
    population_size: int = Field(
        description="Per-island population size, as resolved. Usually derived from evaluation_budget rather than set directly.",
    )
    evaluation_budget: int = Field(
        description="Total objective evaluations allowed across the WHOLE archipelago -- every island, every generation, until termination. This, not a generation count, is what sizes a run.",
    )
    evaluation_budget_per_island: int = Field(
        description="evaluation_budget divided among the islands; each island's hard ceiling.",
    )
    target_generations: int = Field(
        description="The generation count the population size was derived to land near. A target, not a limit: a run normally ends on stagnation before reaching it.",
    )
    max_generations: int = Field(description="Safety cap on generations.")
    backend: str = Field(description="Execution backend that launched the islands: 'docker'.")
    datasets: dict[str, Any] = Field(
        description="Provenance of the benchmark instance actually used: name, source (file path or generator), the SHA-256 of the instance file where there is one, and the problem definition as `problem`.",
    )
    migration: dict[str, Any] = Field(
        description="Resolved migration policy: topology, interval, selection, replacement, number of migrants, and the resolved neighbour lists.",
    )
    config: dict[str, Any] = Field(description="Complete resolved run configuration.")
    host: dict[str, Any] = Field(
        default_factory=dict,
        description="Master host facts: platform, python version, cpu count, total memory.",
    )


class IslandStartEvent(IslandEvent):
    """One island has come up and is about to initialise its population."""

    type: Literal["island_start"] = "island_start"
    algorithm: str
    algorithm_params: dict[str, Any] = Field(
        description="Resolved operator parameters actually in force on this island. Logged per-island because heterogeneous-island configurations are a planned experiment, and a run-level copy would then be wrong.",
    )
    benchmark: str
    benchmark_params: dict[str, Any] = Field(description="The benchmark's own description of the instance this island searches.")
    genome_encoding: str = Field(description="GenomeEncoding family this island's individuals use.")
    population_size: int
    evaluation_budget: int | None = Field(
        default=None,
        description="This island's share of the run's evaluation budget; its hard ceiling.",
    )
    island_seed: int = Field(
        description="The seed this island's generator was created from: derived from the run's `seed` when one is set, otherwise drawn from OS entropy. `numpy.random.default_rng(island_seed)` recreates the island's random stream either way.",
    )
    hostname: str
    pid: int
    container_id: str | None = None
    neighbours_out: list[int] = Field(default_factory=list, description="Islands this island may send migrants to.")
    neighbours_in: list[int] = Field(default_factory=list, description="Islands this island may receive migrants from.")
    clock_offset_ns: int | None = Field(
        default=None,
        description="Estimated master_clock - local_clock in nanoseconds. Add to this island's t_wall (x1e9) to place its records on the master timeline.",
    )
    clock_offset_rtt_ns: int | None = Field(default=None, description="Round-trip time of the offset probe; uncertainty is ~rtt/2.")


class IslandEndEvent(IslandEvent):
    """One island finished (or gave up). Absent for an island that crashed."""

    type: Literal["island_end"] = "island_end"
    termination_reason: str
    generations_completed: int
    evaluations_total: int
    best_fitness: float | None = None
    best_genome_hash: str | None = None
    best_individual_id: str | None = None
    best_genome: Any | None = Field(default=None, description="Best genome in FULL representation, regardless of genome mode.")
    migrations_sent: int = 0
    migrations_received: int = 0
    migrants_sent: int = 0
    migrants_received: int = 0
    wallclock_seconds: float
    generations_since_improvement: int | None = Field(
        default=None,
        description="Generations the island's best-so-far went without improving before it stopped. Read together with termination_reason it says whether the island converged or simply ran out of budget.",
    )
    algorithm_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="Algorithm-specific end-of-run facts that have no cross-algorithm analogue -- GP tree size and depth, a held-out test error, ES step-size statistics.",
    )
    control_channel: dict[str, Any] = Field(
        default_factory=dict,
        description="Transport health for this island: failed control calls and the last control error, and under `broker` the records Redis had acknowledged before this one, the errors its writer retried past, and the last of them.",
    )


class RunEndEvent(BaseEvent):
    """Last record of a run, written by the master."""

    type: Literal["run_end"] = "run_end"
    ended_at: str
    termination_reason: str
    error: str | None = Field(
        default=None,
        description="Why the run failed, in words fit to show a user; absent unless termination_reason is error or time_limit. For error: what the master hit, then why each failed island failed, the same text as the error diagnostic just before run_end. For time_limit: that the Runner's time limit stopped the run.",
    )
    wallclock_seconds: float
    islands_completed: int
    islands_failed: int
    total_evaluations: int
    total_migration_events: int
    total_migrants: int
    global_best_fitness: float | None = None
    global_best_island: int | None = None
    global_best_genome_hash: str | None = None
    global_best_genome: Any | None = None
    per_island: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-island summary keyed by island id as a string (JSON object keys are strings; do not expect integer keys after a round trip).",
    )


class DiagnosticEvent(BaseEvent):
    """Free-form Runner diagnostics kept in-band with the run."""

    type: Literal["diagnostic"] = "diagnostic"
    level: str = DiagnosticLevel.INFO.value
    message: str
    context: dict[str, Any] = Field(default_factory=dict)
