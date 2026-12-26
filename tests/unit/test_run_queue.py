from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Callable

import pytest

from orchestrator.settings import ServiceSettings
from service import run_queue
from service.presets import load_presets
from service.run_queue import RunQueue

from ..log_reader import new_run_id


class _Master:
    def __init__(self) -> None:
        self.attrs = {"State": {"Running": True}}
        self.signals: list[str] = []
        self.answers = threading.Event()
        self.answers.set()
        self.asked = threading.Event()

    def reload(self) -> None:
        self.asked.set()
        self.answers.wait(5)

    def kill(self, signal: str) -> None:
        self.signals.append(signal)


@pytest.fixture
def masters(monkeypatch) -> dict[str, _Master]:
    started: dict[str, _Master] = {}

    def create(_docker, _settings, run_id: str, *_args) -> _Master:
        started[run_id] = _Master()
        return started[run_id]

    monkeypatch.setattr(run_queue, "create_master", create)
    monkeypatch.setattr(run_queue, "_POLL_SECONDS", 0.01)
    return started


@pytest.fixture
def queue(masters):
    queue = RunQueue(ServiceSettings(max_concurrent_runs=2))
    queue.redis = SimpleNamespace(xlen=lambda _key: 0, xrevrange=lambda _key, count: [])
    queue._docker = SimpleNamespace(
        containers=SimpleNamespace(list=lambda **_: []),
        networks=SimpleNamespace(list=lambda **_: []),
    )
    queue.start()
    yield queue
    for master in masters.values():
        master.answers.set()
    queue.stop()


def _submit(queue: RunQueue) -> str:
    run_id = new_run_id()
    queue.submit(run_id, "request", load_presets()["DE_Sphere"].build(run_id, {}))
    return run_id


def _wait_until(condition: Callable[[], object]) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_requests_are_answered_while_docker_hangs(queue, masters):
    stuck = _submit(queue)
    _wait_until(lambda: stuck in masters)
    masters[stuck].asked.clear()
    masters[stuck].answers.clear()
    assert masters[stuck].asked.wait(5)

    started = time.monotonic()
    other = _submit(queue)
    waiting = _submit(queue)
    assert [queue.get(run_id)["state"] for run_id in (stuck, other, waiting)] == ["running", "running", "queued"]
    assert queue.cancel(stuck)[0] == 202
    assert queue.cancel(waiting)[0] == 200
    assert time.monotonic() - started < 1

    masters[stuck].answers.set()
    _wait_until(lambda: masters[stuck].signals == ["SIGTERM"])
    _wait_until(lambda: other in masters)
    assert waiting not in masters


def test_a_run_cancelled_while_its_master_starts_is_still_stopped(queue, masters, monkeypatch):
    create, starting, proceed = run_queue.create_master, threading.Event(), threading.Event()

    def slow_create(*args):
        starting.set()
        proceed.wait(5)
        return create(*args)

    monkeypatch.setattr(run_queue, "create_master", slow_create)
    run_id = _submit(queue)
    assert starting.wait(5)
    assert queue.cancel(run_id)[0] == 202
    proceed.set()
    _wait_until(lambda: run_id in masters and masters[run_id].signals == ["SIGTERM"])


def test_one_broken_container_does_not_stop_the_others_from_being_watched(queue, masters, monkeypatch):
    broken, other = _submit(queue), _submit(queue)
    _wait_until(lambda: len(masters) == 2)

    def fail() -> None:
        raise OSError("docker answered 500")

    monkeypatch.setattr(masters[broken], "reload", fail)
    masters[other].attrs["State"]["Running"] = False
    _wait_until(lambda: queue.get(other)["state"] == "failed")
    assert queue.get(broken)["state"] == "running"


def test_stopping_right_after_a_submit_still_starts_the_run(queue, masters):
    run_id = _submit(queue)
    queue.stop()
    assert run_id in masters
