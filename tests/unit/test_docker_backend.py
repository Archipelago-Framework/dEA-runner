from __future__ import annotations

from types import SimpleNamespace

import docker
import docker.errors
import pytest
import requests

from orchestrator.backends.docker_backend import DockerBackend
from orchestrator.settings import ServiceSettings


class _Container:
    def __init__(self, *, running: bool = True, error: Exception | None = None) -> None:
        self.attrs = {"State": {"Running": running}}
        self.error = error
        self.signals: list[str] = []

    def reload(self) -> None:
        if self.error is not None:
            raise self.error

    def kill(self, signal: str) -> None:
        if self.error is not None:
            raise self.error
        self.signals.append(signal)


@pytest.fixture
def backend(monkeypatch) -> DockerBackend:
    monkeypatch.setattr(docker, "from_env", lambda: SimpleNamespace(ping=lambda: True))
    return DockerBackend(run_id="run-20261031T120000Z-1a2b3c4d", settings=ServiceSettings())


@pytest.mark.parametrize(
    "error",
    [
        docker.errors.APIError("500 Server Error"),
        requests.exceptions.ConnectionError("connection reset"),
        requests.exceptions.ReadTimeout("read timed out"),
    ],
)
def test_an_island_docker_cannot_answer_for_still_counts_as_running(backend, error):
    backend._containers = {
        0: _Container(),
        1: _Container(error=error),
        2: _Container(running=False),
        3: _Container(error=docker.errors.NotFound("no such container")),
    }
    assert backend.running_islands() == [0, 1]


def test_a_docker_error_does_not_keep_the_stop_from_the_other_islands(backend):
    islands = [_Container(), _Container(error=docker.errors.APIError("500 Server Error")), _Container()]
    backend._containers = dict(enumerate(islands))
    backend.signal_all("SIGTERM")
    assert [island.signals for island in islands] == [["SIGTERM"], [], ["SIGTERM"]]
