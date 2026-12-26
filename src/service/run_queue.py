from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from typing import Any

import docker
import docker.errors
import redis

from orchestrator.config import RunConfig
from orchestrator.redis_stream import stream_key
from orchestrator.settings import ServiceSettings

from .master_container import create_master, master_failure, remove_containers, started_at

_POLL_SECONDS = 0.5
_RESIGNAL_SECONDS = 2.0
# The master enforces its own time limit, so this only catches one that has stopped working.
_BACKSTOP_MARGIN_SECONDS = 60.0

QUEUED, RUNNING, FINISHED, FAILED, CANCELLED = "queued", "running", "finished", "failed", "cancelled"


class Conflict(Exception):
    pass


class BrokerUnavailable(Exception):
    pass


@dataclass
class Run:
    run_id: str
    request: str
    num_islands: int
    config: RunConfig | None = None
    state: str = QUEUED
    error: str | None = None
    container: Any | None = None
    started_at: float = 0.0
    cancel_requested: bool = False
    last_signal: float = 0.0

    def view(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "state": self.state, "error": self.error}


# The backend may write its own abort entry into the stream, which is skipped.
def _runner_record(entry: tuple[bytes, dict[bytes, bytes]]) -> dict[str, Any] | None:
    if entry[1].get(b"kind") == b"abort":
        return None
    data = entry[1].get(b"data")
    try:
        record = json.loads(data) if data is not None else None
    except ValueError:
        return None
    return record if isinstance(record, dict) and "type" in record and "seq" in record else None


def _stream_length(client: redis.Redis, run_id: str) -> int:
    try:
        return int(client.xlen(stream_key(run_id)))
    except redis.RedisError as exc:
        raise BrokerUnavailable(f"cannot reach Redis: {exc}") from exc


def _stream_outcome(client: redis.Redis, run_id: str) -> tuple[str, str | None] | None:
    try:
        # run_end is last, or just behind entries the backend added.
        entries = client.xrevrange(stream_key(run_id), count=8)
    except redis.RedisError as exc:
        raise BrokerUnavailable(f"cannot reach Redis: {exc}") from exc
    last = next((record for record in map(_runner_record, entries) if record is not None), None)
    if last is None or last.get("type") != "run_end":
        return None
    reason = last.get("termination_reason")
    if reason == "completed":
        return FINISHED, None
    if reason == "aborted":
        return CANCELLED, None
    return FAILED, last.get("error") or f"the run ended with termination_reason {reason!r}"


# Stopping leaves running masters alone, and the next service to start adopts them.
# Queued runs live only here, so a restart loses them.
class RunQueue:
    def __init__(self, settings: ServiceSettings) -> None:
        self.settings = settings
        self.redis = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=5)
        self._docker: Any | None = None
        self._runs: dict[str, Run] = {}
        self._waiting: deque[str] = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def docker(self) -> Any:
        if self._docker is None:
            self._docker = docker.from_env()
        return self._docker

    def start(self) -> None:
        self._adopt()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="run-queue", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def submit(self, run_id: str, request: str, config: RunConfig) -> dict[str, Any]:
        entries = 0 if run_id in self._runs else _stream_length(self.redis, run_id)
        with self._lock:
            known = self._runs.get(run_id)
            if known is not None:
                if known.request != request:
                    raise Conflict(f"run_id {run_id!r} was already used with a different preset or overrides")
                return known.view()
            if entries:
                raise Conflict(
                    f"{stream_key(run_id)} already holds {entries} entries, but this Runner has no "
                    "record of the run (it may have restarted); choose a new run_id"
                )
            run = self._runs[run_id] = Run(run_id, request, config.num_islands, config=config)
            self._waiting.append(run_id)
            self._assign_slots()
            return run.view()

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            known = self._runs.get(run_id)
            if known is not None:
                return known.view()
        outcome = _stream_outcome(self.redis, run_id)
        if outcome is None:
            return None
        state, error = outcome
        return {"run_id": run_id, "state": state, "error": error}

    def cancel(self, run_id: str) -> tuple[int, dict[str, Any]] | None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                if run.state == QUEUED:
                    self._waiting.remove(run_id)
                    run.state = CANCELLED
                    return 200, run.view()
                if run.state == RUNNING:
                    run.cancel_requested = True
                    return 202, run.view()
                return 200, run.view()
        view = self.get(run_id)
        return None if view is None else (200, view)

    def redis_reachable(self) -> str | None:
        try:
            self.redis.ping()
        except redis.RedisError as exc:
            return f"cannot reach Redis: {exc}"
        return None

    def _loop(self) -> None:
        stopping = False
        while not stopping:
            # The last pass after a stop launches the runs already reported as running.
            stopping = self._stop.wait(_POLL_SECONDS)
            with self._lock:
                self._assign_slots()
                running = [run for run in self._runs.values() if run.state == RUNNING]
            for run in running:
                try:
                    self._advance(run)
                except Exception:
                    # One failed poll must not leave a run unwatched for good.
                    traceback.print_exc(file=sys.stderr)

    def _capacity_for(self, run: Run) -> bool:
        running = [other for other in self._runs.values() if other.state == RUNNING]
        if len(running) >= self.settings.max_concurrent_runs:
            return False
        in_use = sum(other.num_islands + 1 for other in running)
        return in_use + run.num_islands + 1 <= self.settings.max_containers

    # The caller holds the lock.
    def _assign_slots(self) -> None:
        while self._waiting and self._capacity_for(self._runs[self._waiting[0]]):
            self._runs[self._waiting.popleft()].state = RUNNING

    def _adopt(self) -> None:
        containers = self.docker.containers.list(all=True, filters={"label": ["app=archipelago", "component=master"]})
        for container in containers:
            labels = container.labels
            run_id = labels["archipelago.run_id"]
            self._runs[run_id] = Run(
                run_id,
                labels.get("archipelago.request", ""),
                int(labels.get("archipelago.num_islands", "6")),
                state=RUNNING,
                container=container,
                started_at=started_at(container),
            )

    # Only the loop's thread uses Docker, and never while holding the lock.
    # A slow daemon therefore can't hold up a request.
    def _advance(self, run: Run) -> None:
        if run.container is None:
            if run.cancel_requested:
                self._settle(run, CANCELLED, None)
                return
            try:
                run.container = create_master(self.docker, self.settings, run.run_id, run.request, run.config)
                run.started_at = time.time()
            except Exception as exc:
                self._settle(run, FAILED, f"could not start the run's master container: {exc}")
            return

        try:
            run.container.reload()
            running = bool(run.container.attrs.get("State", {}).get("Running"))
        except docker.errors.NotFound:
            running = False

        backstop = self.settings.run_time_limit_seconds + self.settings.bye_timeout_seconds + _BACKSTOP_MARGIN_SECONDS
        if running and time.time() - run.started_at <= backstop:
            # A SIGTERM sent before the master installs its handler is lost, so it is repeated.
            if run.cancel_requested and time.time() - run.last_signal >= _RESIGNAL_SECONDS:
                run.last_signal = time.time()
                self._kill(run, "SIGTERM")
            return

        if running:
            self._kill(run, "SIGKILL")
            state, error = FAILED, f"the run's master did not stop within {backstop:g} s; killed"
        else:
            try:
                state, error = _stream_outcome(self.redis, run.run_id) or (FAILED, master_failure(run.container))
            except BrokerUnavailable:
                return  # read it on a later poll, once Redis answers again
        try:
            remove_containers(self.docker, run.run_id)
        finally:
            self._settle(run, state, error)

    def _settle(self, run: Run, state: str, error: str | None) -> None:
        with self._lock:
            run.state, run.error = state, error

    def _kill(self, run: Run, signal: str) -> None:
        try:
            run.container.kill(signal=signal)
        except Exception:
            pass  # it has exited already
