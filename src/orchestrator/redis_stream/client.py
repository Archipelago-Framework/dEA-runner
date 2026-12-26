"""Broker health checks and access to a run's existing stream."""

from __future__ import annotations

import json
import time
from typing import Any, Iterator

import redis
from redis.backoff import NoBackoff
from redis.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ResponseError,
)
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.retry import Retry

from archipelago_logging import LogValidationError, RecordKind

_FIRST_BACKOFF_SECONDS = 0.1
_MAX_BACKOFF_SECONDS = 2.0
_SEARCH_CHUNK = 1000


def stream_key(run_id: str) -> str:
    """The run's stream of records, ``run:{run_id}:runner_logs``, as the backend's requirements name it."""
    return f"run:{run_id}:runner_logs"


class BrokerError(RuntimeError):
    """Records cannot be appended to Redis, so the run cannot continue without losing them."""


def ping_broker(url: str, timeout: float) -> None:
    """Return once Redis at ``url`` answers; raise :class:`BrokerError` after ``timeout`` seconds."""
    client = redis.Redis.from_url(url, socket_timeout=timeout, socket_connect_timeout=timeout, retry=Retry(NoBackoff(), 0))
    gives_up_at = time.monotonic() + timeout
    backoff = _FIRST_BACKOFF_SECONDS
    try:
        while True:
            try:
                client.ping()
                return
            except (AuthenticationError, AuthorizationError) as exc:
                raise BrokerError(f"Redis refused the runner's credentials: {exc}") from exc
            except (RedisConnectionError, RedisTimeoutError) as exc:
                now = time.monotonic()
                if now >= gives_up_at:
                    raise BrokerError(f"cannot reach Redis within {timeout:g} s: {exc}") from exc
                time.sleep(min(backoff, gives_up_at - now))
                backoff = min(backoff * 2, _MAX_BACKOFF_SECONDS)
            except ResponseError as exc:
                raise BrokerError(f"Redis refused the runner: {exc}") from exc
    finally:
        client.close()


def stream_length(url: str, key: str) -> int:
    """How many entries a stream holds; 0 when it does not exist."""
    client = redis.Redis.from_url(url)
    try:
        return int(client.xlen(key))
    except ResponseError as exc:
        raise BrokerError(f"cannot read {key}: {exc}") from exc
    finally:
        client.close()


def read_stream(url: str, key: str) -> Iterator[dict[str, Any]]:
    """Yield the records in a stream, oldest first, checking each entry's shape on the way."""
    client = redis.Redis.from_url(url, decode_responses=True)
    try:
        start = "-"
        while True:
            entries = client.xrange(key, start, "+", count=_SEARCH_CHUNK)
            for entry_id, fields in entries:
                if set(fields) != {"kind", "data"}:
                    raise LogValidationError(f"entry {entry_id}: fields {sorted(fields)}, expected kind and data")
                record = json.loads(fields["data"])
                expected = RecordKind.of(record.get("type", "")).value
                if fields["kind"] != expected:
                    raise LogValidationError(f"entry {entry_id}: kind {fields['kind']!r} on a {record.get('type')!r} record, expected {expected!r}")
                yield record
            if len(entries) < _SEARCH_CHUNK:
                return
            start = f"({entries[-1][0]}"
    finally:
        client.close()
