from __future__ import annotations

import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from orchestrator.config import RUN_CONFIG_ENV, RunConfig
from orchestrator.docker_backend import MASTER_CONTAINER_NAME_ENV
from orchestrator.settings import ServiceSettings


def master_container_name(run_id: str) -> str:
    return f"archipelago-{run_id[-8:]}-master"


def started_at(container: Any) -> float:
    stamp = container.attrs.get("State", {}).get("StartedAt", "")
    try:
        return datetime.fromisoformat(stamp[:26].rstrip("Z") + "+00:00").timestamp()
    except ValueError:
        return time.time()


def create_master(docker: Any, settings: ServiceSettings, run_id: str, request: str, config: RunConfig) -> Any:
    name = master_container_name(run_id)
    options: dict[str, Any] = {
        "command": ["python", "-m", "orchestrator.master"],
        "name": name,
        "environment": {
            **settings.to_env(),
            RUN_CONFIG_ENV: config.model_dump_json(),
            MASTER_CONTAINER_NAME_ENV: name,
            "PYTHONUNBUFFERED": "1",
        },
        "labels": {
            "app": "archipelago",
            "component": "master",
            "archipelago.run_id": run_id,
            "archipelago.request": request,
            "archipelago.num_islands": str(config.num_islands),
        },
        "volumes": {"/var/run/docker.sock": {"bind": "/var/run/docker.sock", "mode": "rw"}},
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
    if not Path("/.dockerenv").exists():
        return None
    try:
        return docker.containers.get(socket.gethostname())
    except Exception:
        return None


def master_failure(container: Any) -> str:
    try:
        code = container.attrs.get("State", {}).get("ExitCode")
        lines = container.logs(tail=20).decode("utf-8", errors="replace").strip().splitlines()
    except Exception:
        return "the run's master container disappeared before ending the run's stream"
    last = lines[-1].strip() if lines else ""
    reason = f"the run's master stopped without ending the run's stream (exit code {code})"
    return f"{reason}: {last}" if last else reason


def remove_containers(docker: Any, run_id: str) -> None:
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
