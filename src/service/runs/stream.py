"""Recover run outcomes from Redis when a master exits or the service restarts."""

from __future__ import annotations

import json
from typing import Any

import redis

from orchestrator.redis_stream import stream_key

from .state import CANCELLED, FAILED, FINISHED, BrokerUnavailable

_TAIL_ENTRIES = 8
"""How many of a stream's last entries are searched for the Runner's own last record."""


def _runner_record(entry: tuple[bytes, dict[bytes, bytes]]) -> dict[str, Any] | None:
    """The record a stream entry carries if the Runner wrote it, else None.

    The backend's abort (``kind: abort``, ``data: {"error": …}``) is not, and neither is anything
    else without a record's ``type`` and ``seq``.
    """
    if entry[1].get(b"kind") == b"abort":
        return None
    data = entry[1].get(b"data")
    try:
        record = json.loads(data) if data is not None else None
    except ValueError:
        return None
    return record if isinstance(record, dict) and "type" in record and "seq" in record else None


def stream_length(client: redis.Redis, run_id: str) -> int:
    try:
        return int(client.xlen(stream_key(run_id)))
    except redis.RedisError as exc:
        raise BrokerUnavailable(f"cannot reach Redis: {exc}") from exc


def stream_outcome(client: redis.Redis, run_id: str) -> tuple[str, str | None] | None:
    """How the run ended, from its stream's ``run_end``; None if the stream has none.

    ``completed`` is finished and ``aborted`` cancelled; anything else — ``error``, and
    ``time_limit``, which the backend also treats as a failure — is failed, with
    ``run_end.error`` as the reason. Entries the Runner did not write (the backend's
    ``abort``, in whatever shape) are looked past: the backend may write one while a master is
    still running, during a Runner restart say, and the master's ``run_end`` lands after it.
    """
    try:
        entries = client.xrevrange(stream_key(run_id), count=_TAIL_ENTRIES)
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
