from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import docker
import docker.errors

from .config import ISLAND_CONFIG_ENV
from .settings import ServiceSettings

# Set by the Runner service when it starts the master in a container.
MASTER_CONTAINER_NAME_ENV = "MASTER_CONTAINER_NAME"


@dataclass
class IslandSpec:
    island_id: int
    run_id: str
    config_json: str
    control_host: str
    control_port: int


class DockerUnavailable(RuntimeError):
    pass


class DockerBackend:
    name = "docker"

    def __init__(self, *, run_id: str, settings: ServiceSettings) -> None:
        try:
            self.client = docker.from_env()
            self.client.ping()
        except Exception as exc:
            raise DockerUnavailable(
                f"cannot reach the Docker daemon ({exc}). Check that it is running and that this user is in the `docker` group"
            ) from exc

        self.settings = settings
        self.image = settings.island_image
        self.cpus = settings.island_cpus
        self.memory = settings.island_memory
        self.labels = {
            "app": "archipelago",
            "component": "island",
            "archipelago.run_id": run_id,
        }

        self._containers: dict[int, Any] = {}
        self.island_network = f"archipelago-{run_id[-8:]}"
        self._created_network: Any | None = None
        self.master_alias: str | None = None
        self._master_container: Any | None = None
        self._master_networks: list[str] = []

    def prepare(self) -> None:
        try:
            self.client.images.get(self.image)
        except docker.errors.ImageNotFound:
            raise DockerUnavailable(
                f"island image {self.image!r} not found. Build it with:  docker build --network=host -f docker/Dockerfile.island -t {self.image} ."
            ) from None
        self._ensure_network()

    MASTER_ALIAS = "archipelago-master"

    def _ensure_network(self) -> None:
        master = self._own_container()

        if master is not None and master.attrs["HostConfig"]["NetworkMode"] != "host":
            # Islands join the master's networks to reach Redis at the same address.
            self._master_networks = sorted(master.attrs["NetworkSettings"]["Networks"])
            self._created_network = self.client.networks.create(self.island_network, driver="bridge", labels=self.labels)
            self._attach_master(master)
        else:
            self.island_network = "host"

    def _attach_master(self, container: Any) -> None:
        try:
            self.client.networks.get(self.island_network).connect(container.id, aliases=[self.MASTER_ALIAS])
        except Exception as exc:
            raise DockerUnavailable(
                f"the master is running in container {container.id[:12]} but could not join the island network {self.island_network!r}: {exc}"
            ) from exc
        self._master_container = container
        self.master_alias = self.MASTER_ALIAS

    # Returns None when the master runs on the host.
    def _own_container(self) -> Any | None:
        name = os.environ.get(MASTER_CONTAINER_NAME_ENV)
        if name is None:
            return None
        try:
            return self.client.containers.get(name)
        except Exception as exc:
            raise DockerUnavailable(f"cannot find the master's own container {name!r}: {exc}") from exc

    # Also the island's node_id in the log.
    @staticmethod
    def container_name(run_id: str, island_id: int) -> str:
        return f"archipelago-{run_id[-8:]}-island-{island_id:02d}"

    def launch(self, spec: IslandSpec) -> str:
        command = [
            "--run-id",
            spec.run_id,
            "--island-id",
            str(spec.island_id),
            "--control-host",
            spec.control_host,
            "--control-port",
            str(spec.control_port),
        ]
        container_name = self.container_name(spec.run_id, spec.island_id)
        environment = {
            **self.settings.to_env(),
            "PYTHONUNBUFFERED": "1",
            "IN_ARCHIPELAGO_CONTAINER": "1",
            "ISLAND_CONTAINER_NAME": container_name,
            ISLAND_CONFIG_ENV: spec.config_json,
        }
        container = self.client.containers.create(
            self.image,
            command=command,
            name=container_name,
            labels={**self.labels, "archipelago.island_id": str(spec.island_id)},
            environment=environment,
            network=self.island_network,
            nano_cpus=int(self.cpus * 1e9),
            mem_limit=self.memory,
            auto_remove=False,
            working_dir="/archipelago",
        )
        self._containers[spec.island_id] = container
        for network in self._master_networks:
            self.client.networks.get(network).connect(container)
        container.start()
        return container_name

    # Read before cleanup removes the container, so a crash before the goodbye is still explained.
    def exit_report(self, island_id: int) -> dict[str, Any]:
        container = self._containers.get(island_id)
        if container is None:
            return {"exit_code": None, "log_tail": "no container was created for this island"}
        try:
            container.reload()
            exit_code = container.attrs.get("State", {}).get("ExitCode")
            log_tail = container.logs(tail=40).decode("utf-8", errors="replace")
        except Exception as exc:
            return {"exit_code": None, "log_tail": f"could not read the container: {exc}"}
        return {"exit_code": exit_code, "log_tail": log_tail.strip()}

    def running_islands(self) -> list[int]:
        result: list[int] = []
        for island_id, container in self._containers.items():
            try:
                container.reload()
            except docker.errors.NotFound:
                continue
            except OSError:
                # Every Docker API and connection error is an OSError.
                # An unanswered question must not count as an exit, or the run would end with live islands.
                result.append(island_id)
                continue
            if container.attrs.get("State", {}).get("Running"):
                result.append(island_id)
        return result

    def signal_all(self, signal: str = "SIGTERM") -> None:
        for container in self._containers.values():
            try:
                container.kill(signal=signal)
            except OSError:
                pass  # it has exited, or Docker didn't answer and the island hears the stop on its next heartbeat

    def kill(self, island_ids: list[int]) -> None:
        for island_id in island_ids:
            container = self._containers.get(island_id)
            if container is None:
                continue
            try:
                container.kill()
            except Exception:
                pass

    def cleanup(self) -> None:
        for container in self._containers.values():
            try:
                container.remove(force=True)
            except Exception:
                pass
        self._containers.clear()

        if self._master_container is not None and self._created_network is not None:
            try:
                self._created_network.disconnect(self._master_container.id, force=True)
            except Exception:
                pass
        self._master_container = None
        self.master_alias = None

        if self._created_network is not None:
            try:
                self._created_network.remove()
            except Exception:
                pass
            self._created_network = None

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "image": self.image,
            "cpus": self.cpus,
            "memory": self.memory,
            "network": self.island_network,
            "network_created_for_this_run": self._created_network is not None,
            "master_networks": self._master_networks,
            "master_in_container": self.master_alias is not None,
            "labels": self.labels,
        }
