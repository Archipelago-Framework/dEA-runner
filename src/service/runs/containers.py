"""Launch master containers and clean up a run's Docker resources."""

from __future__ import annotations

import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from orchestrator.backends import MASTER_CONTAINER_NAME_ENV
from orchestrator.config import RUN_CONFIG_ENV
from orchestrator.settings import ServiceSettings

from .state import Run

DOCKER_SOCKET = "/var/run/docker.sock"


def master_container_name(run_id: str) -> str:
    """The run's master container, named like its islands."""
    return f"archipelago-{run_id[-8:]}-master"


def started_at(container: Any) -> float:
    """When a container started, as a Unix time; now if Docker's timestamp cannot be read."""
    stamp = container.attrs.get("State", {}).get("StartedAt", "")
    try:
        return datetime.fromisoformat(stamp[:26].rstrip("Z") + "+00:00").timestamp()
    except ValueError:
        return time.time()


def create_master(docker: Any, settings: ServiceSettings, run: Run) -> Any:
    """Start the run's master container, on the service's own networks."""
    assert run.config is not None
    name = master_container_name(run.run_id)
    options: dict[str, Any] = {
        "command": ["python", "-m", "orchestrator.master"],
        "name": name,
        "environment": {
            **settings.to_env(),
            RUN_CONFIG_ENV: run.config.model_dump_json(),
            MASTER_CONTAINER_NAME_ENV: name,
            "PYTHONUNBUFFERED": "1",
        },
        "labels": {
            "app": "archipelago",
            "component": "master",
            "archipelago.run_id": run.run_id,
            "archipelago.request": run.request,
            "archipelago.num_islands": str(run.num_islands),
        },
        "volumes": {DOCKER_SOCKET: {"bind": DOCKER_SOCKET, "mode": "rw"}},
    }
    own = _own_container(docker)
    networks = sorted(own.attrs["NetworkSettings"]["Networks"]) if own is not None else []
    if networks:
        options["network"] = networks[0]
    else:
        # The service runs on the host, so the master and its islands share the host's network.
        options["network_mode"] = "host"
    container = docker.containers.create(settings.master_image, **options)
    try:
        for network in networks[1:]:
            docker.networks.get(network).connect(container)
        container.start()
    except Exception:
        container.remove(force=True)
        raise
    return container


def _own_container(docker: Any) -> Any | None:
    """The container the service runs in, or None when it runs on the host."""
    if not Path("/.dockerenv").exists():
        return None
    try:
        return docker.containers.get(socket.gethostname())
    except Exception:
        return None


def master_failure(run: Run) -> str:
    """Why a master stopped without ending its stream: its exit code and last line."""
    try:
        code = run.container.attrs.get("State", {}).get("ExitCode")
        lines = run.container.logs(tail=20).decode("utf-8", errors="replace").strip().splitlines()
    except Exception:
        return "the run's master container disappeared before ending the run's stream"
    last = lines[-1].strip() if lines else ""
    reason = f"the run's master stopped without ending the run's stream (exit code {code})"
    return f"{reason}: {last}" if last else reason


def remove_containers(docker: Any, run_id: str) -> None:
    """Remove the run's master and anything of its run still left (normally nothing)."""
    for container in docker.containers.list(all=True, filters={"label": f"archipelago.run_id={run_id}"}):
        try:
            container.remove(force=True)
        except Exception:
            pass
    for network in docker.networks.list(names=[f"archipelago-{run_id[-8:]}"]):
        try:
            network.remove()
        except Exception:
            pass
