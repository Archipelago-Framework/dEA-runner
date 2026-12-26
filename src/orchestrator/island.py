"""The island loop: one subpopulation, one algorithm, one log stream."""

from __future__ import annotations

import argparse
import dataclasses
import os
import signal
import socket
import sys
import time
import traceback
from typing import Any

import numpy as np

from algorithms.base import Algorithm, Individual, IslandContext
from algorithms.registry import create_algorithm
from archipelago_logging import (
    EventLogger,
    GenomePolicy,
    IndividualIdMinter,
    TerminationReason,
)
from benchmarks.registry import create_problem

from .config import ISLAND_CONFIG_ENV, RunConfig
from .control.client import ControlClient
from .migration.exchange import dispatch_migrants, integrate_delivery
from .redis_stream import BrokerError, RedisStreamWriter, ping_broker, stream_key
from .results import IslandResult, algorithm_summary
from .seeding import seed_for_island
from .settings import ServiceSettings
from .migration.topology import build_topology

CONTROL_CONNECT_TIMEOUT_SECONDS = 60.0
"""How long an island retries the master's control socket at startup before running standalone
(no migration). Containers can take several seconds to start, so this needs headroom."""

__all__ = ["IslandRunner", "IslandResult", "main", "resolve_node_id", "run_island"]


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or bool(os.environ.get("IN_ARCHIPELAGO_CONTAINER"))


def resolve_node_id() -> str:
    """Identify the physical node this island runs on."""
    name = os.environ.get("ISLAND_CONTAINER_NAME")
    if name:
        return name
    hostname = socket.gethostname()
    if _in_container():
        return hostname
    return f"{hostname}:{os.getpid()}"


class IslandRunner:
    """Runs one island to completion."""

    def __init__(
        self,
        config: RunConfig,
        settings: ServiceSettings,
        island_id: int,
        run_id: str,
        *,
        control_address: tuple[str, int] | None = None,
        container_id: str | None = None,
    ) -> None:
        self.config = config
        self.settings = settings
        self.island_id = island_id
        self.run_id = run_id
        self.node_id = resolve_node_id()
        if container_id is None and _in_container():
            container_id = self.node_id
        self.container_id = container_id

        self.writer = RedisStreamWriter(
            settings.redis_url,
            stream_key(run_id),
            buffer_records=settings.broker_buffer_records,
            stall_seconds=settings.broker_stall_seconds,
        )
        self.logger = EventLogger(
            run_id,
            f"island:{island_id}",
            self.writer,
            island_id=island_id,
            node_id=self.node_id,
        )

        self.control: ControlClient | None = None
        if control_address is not None:
            self.control = ControlClient(
                control_address[0],
                control_address[1],
                run_id=run_id,
                island_id=island_id,
                node_id=self.node_id,
                connect_timeout=CONTROL_CONNECT_TIMEOUT_SECONDS,
            )

        self.island_seed = seed_for_island(config.seed, island_id)
        self.rng = np.random.default_rng(self.island_seed)

        self.problem = create_problem(config.benchmark, config.benchmark_params)
        self.genome_policy = GenomePolicy(
            mode=config.logging.genome_mode,
            precision_decimals=config.logging.genome_precision_decimals,
        )
        self.population_size = config.resolved_population_size()
        self.budget = config.budget_per_island()
        self._evaluations_per_generation = config.evaluations_per_generation()

        self.ctx = IslandContext(
            island_id=island_id,
            problem=self.problem,
            rng=self.rng,
            logger=self.logger,
            genome_policy=self.genome_policy,
            genome_encoding=None,
            id_minter=IndividualIdMinter(island_id),
            max_evaluations=self.budget,
        )

        algorithm_params = dict(config.algorithm_params)
        if config.algorithm.lower() == "pso":
            algorithm_params.setdefault("total_generations", config.projected_generations())
        self.algorithm: Algorithm = create_algorithm(config.algorithm, self.ctx, algorithm_params)

        topology = build_topology(config.migration.topology, config.num_islands, **config.migration.topology_params)
        self.neighbours_out = topology.get(island_id, [])
        self.neighbours_in = [source for source, targets in topology.items() if island_id in targets]

        self.phase_offset = int(self.rng.integers(0, config.migration.phase_jitter + 1)) if config.migration.phase_jitter > 0 else 0

        self.clock_offset_ns = 0
        self.migrations_sent = 0
        self.migrations_received = 0
        self.migrants_sent = 0
        self.migrants_received = 0

        self._generations_since_improvement = 0
        self._last_improvement_fitness = self.problem.worst_possible()
        self._population: list[Individual] = []
        self._stop_reason: str | None = None

    def request_stop(self, reason: str) -> None:
        """Ask the island to wind down at the end of its current generation.

        Safe to call from a signal handler: it only sets a flag, and the loop does the logging.
        """
        self._stop_reason = reason

    def _connect_control(self) -> int | None:
        """Reach the master, measure the clock offset and report ready; the round trip, if any."""
        if self.control is not None and self.control.connect():
            offset = self.control.measure_offset()
            self.clock_offset_ns = offset.offset_ns
            self.control.ready(self.clock_offset_ns)
            return offset.rtt_ns
        return None

    def _log_island_start(self, rtt_ns: int | None) -> None:
        self.logger.island_start(
            algorithm=self.config.algorithm,
            algorithm_params=self.algorithm.describe(),
            benchmark=self.config.benchmark,
            benchmark_params=self.problem.describe(),
            genome_encoding=self.algorithm.genome_encoding.value,
            population_size=self.population_size,
            island_seed=self.island_seed,
            hostname=socket.gethostname(),
            pid=os.getpid(),
            container_id=self.container_id,
            neighbours_out=self.neighbours_out,
            neighbours_in=self.neighbours_in,
            clock_offset_ns=self.clock_offset_ns if self.control is not None else None,
            clock_offset_rtt_ns=rtt_ns,
            generation=0,
            evaluation_budget=self.budget,
        )

    def _report(self, result: IslandResult) -> IslandResult:
        """Wait until Redis holds every record, then say goodbye to the master with the result.

        ``BYE`` therefore means: every record this island will ever write is in Redis. If the
        flush fails, the result says so instead.
        """
        try:
            self.logger.flush()
        except BrokerError as exc:
            if result.error is None:
                result = dataclasses.replace(
                    result,
                    termination_reason=TerminationReason.ERROR.value,
                    error=f"{type(exc).__name__}: {exc}",
                )
        if self.control is not None:
            self.control.bye(
                generation=self.ctx.generation,
                evaluations=self.ctx.evaluations,
                result=dataclasses.asdict(result),
            )
            self.control.close()
        try:
            self.logger.close()
        except BrokerError:
            pass  # already in the result
        return result

    def _migration_active(self, generation: int) -> bool:
        return self.config.migration.enabled and self.control is not None and generation >= 1

    def _migration_due(self, generation: int) -> bool:
        return (generation + self.phase_offset) % self.config.migration.interval == 0

    def _should_send(self, generation: int) -> bool:
        """Send on the configured interval, offset by this island's phase jitter."""
        return self._migration_active(generation) and bool(self.neighbours_out) and self._migration_due(generation)

    def _should_poll(self, generation: int) -> bool:
        """Collect arrivals every generation by default; see MigrationConfig."""
        if not self._migration_active(generation) or not self.neighbours_in:
            return False
        return self.config.migration.poll_every_generation or self._migration_due(generation)

    def _send_migrants(self, population: list[Individual], generation: int) -> int:
        """Choose emigrants, dispatch them, and emit one ``migration_send``."""
        assert self.control is not None
        policy = self.config.migration

        batch = dispatch_migrants(self.algorithm, policy, self.control, population, generation)
        if batch is None:
            return 0

        for record in batch.destinations:
            self.logger.migration_send(
                generation=generation,
                migration_id=record["migration_id"],
                source_island=self.island_id,
                dest_island=int(record["dest_island"]),
                source_generation=generation,
                migrant_individual_ids=batch.individual_ids,
                migrant_genome_hashes=batch.genome_hashes,
                migrant_fitnesses=batch.fitnesses,
                num_migrants=len(batch.indices),
                topology=policy.topology,
                selection_policy=policy.selection,
                migration_interval=policy.interval,
                payload_bytes=batch.payload_bytes,
            )
            self.migrations_sent += 1
            self.migrants_sent += len(batch.indices)

        if not policy.copy_migrants:
            for index in sorted(batch.indices, reverse=True):
                population.pop(index)

        return len(batch.destinations)

    def _collect_migrants(self, population: list[Individual], generation: int) -> int:
        """Collect waiting transfers, integrate them, and emit ``migration_arrive``."""
        assert self.control is not None
        policy = self.config.migration
        deliveries = self.control.poll(generation)
        received = 0

        for delivery in deliveries:
            count = integrate_delivery(self.algorithm, policy, population, generation, delivery, self.clock_offset_ns)
            if not count:
                continue
            self.migrations_received += 1
            self.migrants_received += count
            received += count

        return received

    def _emit_generation_end(
        self,
        population: list[Individual],
        generation: int,
        elapsed: float,
        migrants_in: int,
        migrants_out: int,
    ) -> None:
        fitnesses = np.fromiter((individual.fitness for individual in population), dtype=float, count=len(population))

        picker = np.argmax if self.problem.maximising else np.argmin
        best_index = int(picker(fitnesses))
        best = population[best_index]

        diversity, metric, sample_size = self.algorithm.diversity(population)
        hashes = [self.algorithm.genome_hash(individual) for individual in population]

        self.logger.generation_end(
            generation=generation,
            best_fitness=float(np.max(fitnesses) if self.problem.maximising else np.min(fitnesses)),
            mean_fitness=float(np.mean(fitnesses)),
            worst_fitness=float(np.min(fitnesses) if self.problem.maximising else np.max(fitnesses)),
            median_fitness=float(np.median(fitnesses)),
            std_fitness=float(np.std(fitnesses)),
            maximising=self.problem.maximising,
            best_individual_id=best.individual_id,
            best_genome_hash=hashes[best_index],
            best_so_far_fitness=float(self.ctx.best_fitness),
            generations_since_improvement=self._generations_since_improvement,
            diversity=diversity,
            diversity_metric=metric,
            diversity_sample_size=sample_size,
            unique_genome_hashes=len(set(hashes)),
            population_size=len(population),
            evaluations_this_generation=self.ctx.evaluations_this_generation,
            evaluations_total=self.ctx.evaluations,
            wallclock_seconds=elapsed,
            migrants_received_this_generation=migrants_in,
            migrants_sent_this_generation=migrants_out,
        )

    def _update_stagnation(self) -> None:
        """Advance or reset the no-improvement counter for this generation."""
        tolerance = self.config.termination.stagnation_tolerance
        current = self.ctx.best_fitness
        baseline = self._last_improvement_fitness

        if self.problem.maximising:
            improved = current > baseline + tolerance
        else:
            improved = current < baseline - tolerance

        if improved:
            self._last_improvement_fitness = current
            self._generations_since_improvement = 0
        else:
            self._generations_since_improvement += 1

    def _can_afford_another_generation(self) -> bool:
        """Whether the island's remaining budget covers a whole further generation."""
        reserve = self._evaluations_per_generation
        if self.config.migration.enabled and self.neighbours_in:
            reserve += self.config.migration.num_migrants * len(self.neighbours_in)
        return self.ctx.evaluations + reserve <= self.budget

    def _stagnated(self) -> bool:
        limit = self.config.termination.stagnation_generations
        return limit > 0 and self._generations_since_improvement >= limit

    def _reached_target(self) -> bool:
        target = self.config.termination.target_fitness
        if target is None:
            return False
        best = self.ctx.best_individual
        value = self.ctx.best_fitness if best is None or best.objective is None else best.objective
        return self.problem.is_better(value, target) or value == target

    def run(self) -> IslandResult:
        """Run this island to completion, report to the master, and return the result."""
        started = time.monotonic()
        try:
            termination, error = self._evolve(started)
            result = self._result(termination, error, started)
            self.logger.island_end(**result.end_fields(self.writer.stats))
        except BrokerError as exc:
            # Redis is out of reach: nothing more can be logged, but the master can be told.
            result = self._result(TerminationReason.ERROR.value, f"{type(exc).__name__}: {exc}", started)
        return self._report(result)

    def _evolve(self, started: float) -> tuple[str, str | None]:
        """The island loop: the termination reason, and the error text if it failed.

        A ``BrokerError`` propagates: once Redis is gone there is nothing left to log.
        """
        termination = TerminationReason.MAX_GENERATIONS.value
        population: list[Individual] = []
        deadline = started + self.settings.run_time_limit_seconds

        try:
            rtt_ns = self._connect_control()
            ping_broker(self.settings.redis_url, self.settings.broker_connect_timeout_seconds)
            self._log_island_start(rtt_ns)
            self.ctx.generation = 0
            population = self.algorithm.initialize(self.population_size)
            self._population = population
            self._update_stagnation()
            self._emit_generation_end(population, 0, time.monotonic() - started, 0, 0)

            last_heartbeat = time.monotonic()
            for generation in range(1, self.config.termination.max_generations + 1):
                if not self._can_afford_another_generation():
                    termination = TerminationReason.MAX_EVALUATIONS.value
                    break

                generation_started = time.monotonic()
                self.ctx.generation = generation
                self.ctx.evaluations_this_generation = 0

                population = self.algorithm.step(population)
                self._population = population
                self._update_stagnation()

                migrants_out = migrants_in = 0
                if self._should_send(generation):
                    migrants_out = self._send_migrants(population, generation)
                if self._should_poll(generation):
                    migrants_in = self._collect_migrants(population, generation)

                self._emit_generation_end(
                    population,
                    generation,
                    time.monotonic() - generation_started,
                    migrants_in,
                    migrants_out,
                )

                now = time.monotonic()
                if self.control is not None and now - last_heartbeat >= self.settings.heartbeat_seconds:
                    last_heartbeat = now
                    if self.control.heartbeat(
                        generation=generation,
                        evaluations=self.ctx.evaluations,
                        best_fitness=(None if not np.isfinite(self.ctx.best_fitness) else float(self.ctx.best_fitness)),
                    ):
                        termination = TerminationReason.ABORTED.value
                        self.logger.diagnostic("master requested shutdown", level="warning")
                        break

                if self.ctx.budget_exhausted():
                    termination = TerminationReason.MAX_EVALUATIONS.value
                    break
                if self._stagnated():
                    termination = TerminationReason.STAGNATION.value
                    self.logger.diagnostic(
                        "island stopped: best-so-far has not improved",
                        generations_since_improvement=self._generations_since_improvement,
                        stagnation_generations=self.config.termination.stagnation_generations,
                        best_fitness=float(self.ctx.best_fitness),
                    )
                    break
                if self._reached_target():
                    termination = TerminationReason.TARGET_FITNESS_REACHED.value
                    break
                if now >= deadline:
                    termination = TerminationReason.TIME_LIMIT.value
                    break
                if self._stop_reason is not None:
                    termination = TerminationReason.ABORTED.value
                    self.logger.diagnostic(
                        f"{self._stop_reason}; stopping at the end of this generation",
                        level="warning",
                    )
                    break
            else:
                termination = TerminationReason.MAX_GENERATIONS.value

        except BrokerError:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.logger.diagnostic(f"island failed: {error}", level="error")
            return TerminationReason.ERROR.value, error
        return termination, None

    def _result(self, termination: str, error: str | None, started: float) -> IslandResult:
        """What this island reports to the master, from its state now."""
        best = self.ctx.best_individual
        return IslandResult(
            island_id=self.island_id,
            termination_reason=termination,
            generations_completed=self.ctx.generation,
            evaluations_total=self.ctx.evaluations,
            best_fitness=None if best is None else float(best.fitness),
            best_genome_hash=None if best is None else self.algorithm.genome_hash(best),
            best_individual_id=None if best is None else best.individual_id,
            best_genome=None if best is None else self.algorithm.best_genome_full(best),
            migrations_sent=self.migrations_sent,
            migrations_received=self.migrations_received,
            migrants_sent=self.migrants_sent,
            migrants_received=self.migrants_received,
            wallclock_seconds=time.monotonic() - started,
            generations_since_improvement=self._generations_since_improvement,
            algorithm_summary=algorithm_summary(self.algorithm, self._population),
            control_channel={
                "control_available": bool(self.control and self.control.available),
                "failed_control_calls": self.control.failed_calls if self.control else 0,
                "last_control_error": self.control.last_error if self.control else None,
            },
            error=error,
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="orchestrator.island",
        description=f"Run an island for the master, configured by ${ISLAND_CONFIG_ENV}.",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--island-id", type=int, required=True)
    parser.add_argument("--control-host", required=True)
    parser.add_argument("--control-port", type=int, required=True)
    return parser.parse_args(argv)


def run_island(
    config: RunConfig,
    settings: ServiceSettings,
    *,
    run_id: str,
    island_id: int,
    control_address: tuple[str, int],
) -> IslandResult:
    """Run one island to completion and return its result."""
    runner = IslandRunner(config, settings, island_id, run_id, control_address=control_address)

    def _handle_stop(signum: int, _frame: Any) -> None:
        runner.request_stop(f"received signal {signum}")

    for received in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(received, _handle_stop)
        except (ValueError, OSError):
            pass

    return runner.run()


def main(argv: list[str] | None = None) -> int:
    """Run one island; exit non-zero if it failed."""
    args = _parse_args(argv)
    try:
        config = RunConfig.model_validate_json(os.environ[ISLAND_CONFIG_ENV])
        result = run_island(
            config,
            ServiceSettings.from_env(),
            run_id=args.run_id,
            island_id=args.island_id,
            control_address=(args.control_host, args.control_port),
        )
    except Exception:
        # The island never got as far as reporting; the master reads this from the
        # container's log when the container exits without a goodbye.
        traceback.print_exc()
        return 1
    if result.error is not None:
        print(f"island {args.island_id} failed: {result.error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
