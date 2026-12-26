"""Broker access and settings for container tests."""

from __future__ import annotations

from dataclasses import dataclass

import redis

from orchestrator.redis_stream import stream_key
from orchestrator.settings import ServiceSettings

TEST_ISLAND_IMAGE = "archipelago-island:pytest"
TEST_RUNNER_IMAGE = "archipelago-runner:pytest"


@dataclass(frozen=True)
class Broker:
    """A throwaway broker container, configured as the backend runs Redis."""

    name: str
    url: str
    port: int

    def client(self) -> redis.Redis:
        return redis.Redis.from_url(self.url, decode_responses=True)


def create_stream(redis_url: str, run_id: str) -> None:
    key = stream_key(run_id)
    client = redis.Redis.from_url(redis_url)
    client.xgroup_create(key, "created", id="$", mkstream=True)
    client.xgroup_destroy(key, "created")
    client.close()


def settings_for(broker: Broker, **overrides) -> ServiceSettings:
    """Service settings for a test run: the session's images, small containers, quick timeouts."""
    return ServiceSettings(
        **{
            "redis_url": broker.url,
            "island_image": TEST_ISLAND_IMAGE,
            "master_image": TEST_RUNNER_IMAGE,
            "island_memory": "1g",
            "heartbeat_seconds": 0.5,
            "bye_timeout_seconds": 10.0,
            **overrides,
        }
    )
