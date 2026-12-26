from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Any

from archipelago_logging import EventLogger, TerminationReason, iso_now
from archipelago_logging.version import HARNESS_VERSION
from benchmarks.registry import create_problem

from .config import RUN_CONFIG_ENV, RunConfig
from .control.server import ControlServer
from .docker_backend import DockerBackend, IslandSpec
from .migration.topology import build_topology, describe_topology
from .provenance import dataset_provenance, host_facts
from .redis_stream import RedisStreamWriter, ping_broker, stream_key, stream_length
from .results import RunSummary, add_island_results, failure_text, global_best
from .settings import ServiceSettings

_POLL_SECONDS = 0.5


class Master:
    def __init__(self, config: RunConfig, settings: ServiceSettings) -> None:
        self.config = config
        self.settings = settings
        self.run_id = config.run_id
        self.topology = build_topology(config.migration.topology, config.num_islands, **config.migration.topology_params)

        self.writer: RedisStreamWriter | None = None
        self.logger: EventLogger | None = None
        self.server: ControlServer | None = None
        self.backend: DockerBackend | None = None
        self._launched_islands: set[int] = set()
        self._run_started = False
        self._cancel_requested = threading.Event()

    # Safe in a signal handler because it only sets a flag.
    def request_cancel(self) -> None:
        self._cancel_requested.set()

    def _advertise_host(self) -> str:
        if self.backend and self.backend.master_alias:
            return self.backend.master_alias
        # The master is on the host's network, and so are its islands.
        return "127.0.0.1"

    # By the time run_end is written, every island has said goodbye, died or been killed.
    # Nothing may follow run_end in the stream.
    def run(self) -> RunSummary:
        started = time.monotonic()
        stream = self._preflight()
        termination = TerminationReason.COMPLETED.value
        failure: Exception | None = None
        try:
            self._start()
            termination = self._supervise(started)
        except Exception as exc:
            failure = exc
            termination = TerminationReason.ERROR.value
        try:
            stopping = failure is not None or termination in (
                TerminationReason.TIME_LIMIT.value,
                TerminationReason.ABORTED.value,
            )
            if stopping and self.backend is not None and self.server is not None:
                self._wind_down()
            island_results = self._collect_results() if self.backend is not None else []
            summary = self._finish(started, termination, island_results, stream, failure)
        finally:
            self._release()
        if failure is not None:
            raise failure
        return summary

    def _preflight(self) -> str:
        settings = self.settings
        stream = stream_key(self.run_id)
        ping_broker(settings.redis_url, settings.broker_connect_timeout_seconds)
        existing = stream_length(settings.redis_url, stream, settings.broker_connect_timeout_seconds)
        if existing:
            raise FileExistsError(
                f"run_id {self.run_id!r} has already been used: {stream} holds {existing} entries, "
                "and run_start must be the first. Choose a new run_id."
            )
        self.writer = RedisStreamWriter(
            settings.redis_url,
            stream,
            buffer_records=settings.broker_buffer_records,
            stall_seconds=settings.broker_stall_seconds,
        )
        self.logger = EventLogger(self.run_id, "master", self.writer)
        return stream

    def _start(self) -> None:
        assert self.logger is not None
        self.server = ControlServer(
            run_id=self.run_id,
            topology=self.topology,
            logger=self.logger,
            host="0.0.0.0",
            port=0,
            max_pending_per_island=self.config.migration.max_pending_per_island,
            fanout=self.config.migration.fanout,
            evaluation_budget=self.config.evaluation_budget,
            seed=self.config.seed,
        )
        actual_host, actual_port = self.server.start()

        migration_description = {
            **describe_topology(
                self.config.migration.topology,
                self.config.num_islands,
                self.topology,
                **self.config.migration.topology_params,
            ),
            "enabled": self.config.migration.enabled,
            "interval": self.config.migration.interval,
            "num_migrants": self.config.migration.num_migrants,
            "selection": self.config.migration.selection,
            "replacement": self.config.migration.replacement,
            "fanout": self.config.migration.fanout,
            "copy_migrants": self.config.migration.copy_migrants,
            "phase_jitter": self.config.migration.phase_jitter,
        }

        self.backend = DockerBackend(run_id=self.run_id, settings=self.settings)
        self.backend.prepare()
        advertise = self._advertise_host()

        self.logger.run_start(
            started_at=iso_now(),
            harness_version=HARNESS_VERSION,
            algorithm=self.config.algorithm,
            benchmark=self.config.benchmark,
            num_islands=self.config.num_islands,
            population_size=self.config.resolved_population_size(),
            evaluation_budget=self.config.evaluation_budget,
            evaluation_budget_per_island=self.config.budget_per_island(),
            target_generations=self.config.target_generations,
            max_generations=self.config.termination.max_generations,
            backend=self.backend.name,
            datasets=dataset_provenance(self.config),
            migration=migration_description,
            config={
                **self.config.resolved(),
                "_runtime": {
                    "control_host": actual_host,
                    "control_port": actual_port,
                    "advertise_host": advertise,
                    "budget_plan": self.config.budget_plan(),
                    "backend": self.backend.describe(),
                    "settings": self.settings.described(),
                },
            },
            host=host_facts(),
        )
        self._run_started = True
        # A broken or full Redis fails the run here, before any island starts.
        self.logger.flush()

        config_json = self.config.model_dump_json()
        for island_id in range(self.config.num_islands):
            spec = IslandSpec(
                island_id=island_id,
                run_id=self.run_id,
                config_json=config_json,
                control_host=advertise,
                control_port=actual_port,
            )
            node_id = self.backend.launch(spec)
            self._launched_islands.add(island_id)
            self.logger.diagnostic(
                "island container launched",
                island_id=island_id,
                node_id=node_id,
                backend=self.backend.name,
            )

    def _supervise(self, started: float) -> str:
        assert self.backend is not None and self.writer is not None and self.logger is not None
        limit = self.settings.run_time_limit_seconds
        deadline = started + limit
        while True:
            self.writer.raise_if_failed()
            if not self._islands_still_running():
                return TerminationReason.COMPLETED.value
            if self._cancel_requested.is_set():
                self.logger.diagnostic("run cancelled; asking islands to wind down", level="warning")
                return TerminationReason.ABORTED.value
            if time.monotonic() >= deadline:
                self.logger.diagnostic(
                    "wall-clock limit reached; asking islands to wind down",
                    level="warning",
                    time_limit_seconds=limit,
                )
                return TerminationReason.TIME_LIMIT.value
            time.sleep(_POLL_SECONDS)

    def _islands_still_running(self) -> list[int]:
        assert self.backend is not None and self.server is not None
        return [island_id for island_id in self.backend.running_islands() if not self.server.islands[island_id].finished]

    # Islands get bye_timeout_seconds to finish their generation, flush and say goodbye.
    # Any still silent after that are killed.
    def _wind_down(self) -> None:
        assert self.backend is not None and self.server is not None
        self.server.stop_requested.set()
        self.backend.signal_all("SIGTERM")
        grace = self.settings.bye_timeout_seconds
        gives_up_at = time.monotonic() + grace
        while running := self._islands_still_running():
            if time.monotonic() >= gives_up_at:
                self._note(
                    f"islands {running} did not say goodbye within {grace:g} s of being asked to stop; killing them",
                    level="error",
                    islands=running,
                )
                self.backend.kill(running)
                return
            time.sleep(_POLL_SECONDS)

    # An island that never said goodbye crashed, so its exit code and last output say why.
    def _collect_results(self) -> list[dict[str, Any]]:
        assert self.server is not None and self.backend is not None
        results: list[dict[str, Any]] = []
        for island_id in sorted(self._launched_islands):
            reported = self.server.islands[island_id].result
            if reported is not None:
                results.append(reported)
                continue
            report = self.backend.exit_report(island_id)
            error = f"island {island_id} exited without reporting a result (container exit code {report['exit_code']})"
            self._note(error, level="error", island_id=island_id, log_tail=report["log_tail"])
            results.append(
                {
                    "island_id": island_id,
                    "termination_reason": TerminationReason.ERROR.value,
                    "error": f"{error}; last output: {report['log_tail'][-500:]}",
                }
            )
        return results

    def _finish(
        self,
        started: float,
        termination: str,
        island_results: list[dict[str, Any]],
        stream: str,
        failure: Exception | None,
    ) -> RunSummary:
        elapsed = time.monotonic() - started
        failed_islands = [
            result
            for result in island_results
            if result.get("error") is not None or result.get("termination_reason") == TerminationReason.ERROR.value
        ]
        failed = len(failed_islands)
        completed = len(island_results) - failed
        if failed and termination != TerminationReason.ERROR.value:
            termination = TerminationReason.ERROR.value
        total_evaluations = sum(int(result.get("evaluations_total") or 0) for result in island_results)

        best_fitness, best_island, best_hash, best_genome = global_best(island_results, self._maximising())
        per_island = self.server.summary() if self.server is not None else {}
        add_island_results(per_island, island_results)

        error = self._error_text(termination, failure, failed_islands)
        if self.server is not None:
            self.server.stop()
        # Closing records only follow a run_start: a stream must never begin with anything else.
        if self._run_started and self.server is not None and not self.writer.failed:
            self._warn_if_no_island_ever_connected()
            if termination == TerminationReason.ERROR.value:
                self.logger.diagnostic(error, level="error", islands_failed=failed)
            self.logger.run_end(
                ended_at=iso_now(),
                termination_reason=termination,
                error=error,
                wallclock_seconds=elapsed,
                islands_completed=completed,
                islands_failed=failed,
                total_evaluations=total_evaluations,
                total_migration_events=self.server.total_migration_events,
                total_migrants=self.server.total_migrants,
                global_best_fitness=best_fitness,
                global_best_island=best_island,
                global_best_genome_hash=best_hash,
                global_best_genome=best_genome,
                per_island=per_island,
            )
        if not self.writer.failed:
            self.writer.close()

        return RunSummary(
            run_id=self.run_id,
            stream_key=stream,
            termination_reason=termination,
            wallclock_seconds=elapsed,
            islands_completed=completed,
            islands_failed=failed,
            total_evaluations=total_evaluations,
            total_migration_events=self.server.total_migration_events if self.server else 0,
            total_migrants=self.server.total_migrants if self.server else 0,
            global_best_fitness=best_fitness,
            global_best_island=best_island,
            per_island=per_island,
            island_results=island_results,
            error=error,
        )

    # The backend treats a time-limited run as failed, so it gets a reason too.
    def _error_text(self, termination: str, failure: Exception | None, failed_islands: list[dict[str, Any]]) -> str | None:
        if termination == TerminationReason.ERROR.value:
            return failure_text(failure, failed_islands)
        if termination == TerminationReason.TIME_LIMIT.value:
            return f"stopped by the Runner's time limit of {self.settings.run_time_limit_seconds:g} s"
        return None

    def _release(self) -> None:
        if self.server is not None:
            self.server.stop()
        if self.backend is not None:
            self.backend.cleanup()

    # A stream must begin with run_start, so earlier failures only reach the master's output.
    def _note(self, message: str, **context: Any) -> None:
        if self._run_started and self.logger is not None and self.writer is not None and not self.writer.failed:
            self.logger.diagnostic(message, **context)

    def _warn_if_no_island_ever_connected(self) -> None:
        assert self.logger is not None and self.server is not None
        if any(status.ready for status in self.server.islands.values()):
            return
        alias = self.backend.master_alias if self.backend else None
        hint = (
            f"islands reach the master over the run's private Docker network, as {alias!r}"
            if alias
            else "islands share the host's network and reach the master at 127.0.0.1; check for a firewall on that address"
        )
        self.logger.diagnostic(
            f"no island ever connected to the master, so no migration took place; the islands ran independently. Check the control address: {hint}.",
            level="error",
            advertise_host=self._advertise_host(),
            backend=self.backend.name if self.backend else None,
        )

    def _maximising(self) -> bool:
        try:
            return bool(create_problem(self.config.benchmark, self.config.benchmark_params).maximising)
        except Exception:
            return False


# SIGTERM cancels the run.
# The last line printed says why a run failed, for when the stream couldn't be ended.
def main() -> int:
    try:
        config = RunConfig.model_validate_json(os.environ[RUN_CONFIG_ENV])
        master = Master(config, ServiceSettings.from_env())
    except Exception as exc:
        print(f"run failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    signal.signal(signal.SIGTERM, lambda _signum, _frame: master.request_cancel())
    try:
        summary = master.run()
    except Exception as exc:
        print(f"run failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    if summary.error is not None:
        print(summary.error, file=sys.stderr, flush=True)
        return 1
    print(f"run {summary.run_id} ended: {summary.termination_reason}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
