"""Island and run results, including the summaries written to the log."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from algorithms.base import Algorithm, Individual
from archipelago_logging import SinkStats


@dataclass
class IslandResult:
    """What the island loop returns to whoever launched it."""

    island_id: int
    termination_reason: str
    generations_completed: int
    evaluations_total: int
    best_fitness: float | None
    best_genome_hash: str | None
    best_individual_id: str | None
    best_genome: Any | None
    migrations_sent: int
    migrations_received: int
    migrants_sent: int
    migrants_received: int
    wallclock_seconds: float
    generations_since_improvement: int = 0
    algorithm_summary: dict[str, Any] = field(default_factory=dict)
    control_channel: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def end_fields(self, stats: SinkStats) -> dict[str, Any]:
        """The ``island_end`` record: the result, plus how the island's writer fared."""
        fields = asdict(self)
        fields.pop("island_id")
        fields.pop("error")
        fields["generation"] = self.generations_completed
        fields["control_channel"] = {
            **self.control_channel,
            "broker": {
                "acknowledged": stats.written,
                "errors": stats.errors,
                "last_error": stats.last_error,
            },
        }
        return fields


@dataclass
class RunSummary:
    """Everything a caller needs to know about a finished run."""

    run_id: str
    stream_key: str
    termination_reason: str
    wallclock_seconds: float
    islands_completed: int
    islands_failed: int
    total_evaluations: int
    total_migration_events: int
    total_migrants: int
    global_best_fitness: float | None
    global_best_island: int | None
    per_island: dict[str, Any] = field(default_factory=dict)
    island_results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    """Why the run failed, readable by a person; None unless ``termination_reason`` is error or time_limit; the same text as ``run_end.error``."""


def failure_text(failure: Exception | None, failed_islands: list[dict[str, Any]]) -> str:
    """The run's error for a person: what the master hit, then why each failed island failed."""
    parts = []
    if failure is not None:
        parts.append(f"run failed: {type(failure).__name__}: {failure}")
    for result in failed_islands:
        reason = result.get("error") or result.get("termination_reason")
        parts.append(f"island {result.get('island_id')} failed: {reason}")
    return "; ".join(parts)


def algorithm_summary(algorithm: Algorithm, population: list[Individual]) -> dict[str, Any]:
    """Per-algorithm end-of-run facts, where the algorithm offers any."""
    summary: dict[str, Any] = {}
    statistics = getattr(algorithm, "population_statistics", None)
    if callable(statistics) and population:
        try:
            summary.update(statistics(population))
        except Exception:
            pass

    evaluate_test = getattr(algorithm.problem, "evaluate_test", None)
    best = algorithm.ctx.best_individual
    if callable(evaluate_test) and best is not None:
        try:
            value = evaluate_test(best.genome)
            if value is not None:
                summary["test_error"] = float(value)
        except Exception:
            pass
    return summary


def global_best(island_results: list[dict[str, Any]], maximising: bool) -> tuple[float | None, int | None, str | None, Any]:
    """Return the winning fitness, island, genome hash and genome. The first island wins ties."""
    best_fitness: float | None = None
    best_island: int | None = None
    best_hash: str | None = None
    best_genome: Any | None = None
    for result in island_results:
        value = result.get("best_fitness")
        if value is None:
            continue
        value = float(value)
        better = best_fitness is None or (maximising and value > best_fitness) or (not maximising and value < best_fitness)
        if better:
            best_fitness = value
            best_island = int(result.get("island_id", -1))
            best_hash = result.get("best_genome_hash")
            best_genome = result.get("best_genome")

    return best_fitness, best_island, best_hash, best_genome


def add_island_results(per_island: dict[str, Any], island_results: list[dict[str, Any]]) -> None:
    """Add final results to the master's existing per-island control statistics."""
    for result in island_results:
        key = str(result.get("island_id"))
        if key in per_island:
            per_island[key] = {
                **per_island[key],
                "termination_reason": result.get("termination_reason"),
                "best_fitness": result.get("best_fitness"),
                "best_genome_hash": result.get("best_genome_hash"),
                "migrations_sent": result.get("migrations_sent"),
                "migrations_received": result.get("migrations_received"),
                "generations_since_improvement": result.get("generations_since_improvement"),
                "error": result.get("error"),
                "algorithm_summary": result.get("algorithm_summary"),
            }
