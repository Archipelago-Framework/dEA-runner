"""The run's Redis stream, against real Redis 7 and Valkey 8.

The writer lands every record exactly once, in the order written: whether Redis is paused, out
of memory, or the connection drops on either side of the server. The reader checks each entry's
shape, and the reachability check fails fast.
"""

from __future__ import annotations

import json
import threading
import time
import uuid

import pytest

from archipelago_logging import LogValidationError, RecordKind, new_run_id
from orchestrator.config import RunConfig
from orchestrator.master import Master
from orchestrator.redis_stream import (
    BrokerError,
    RedisStreamWriter,
    ping_broker,
    read_stream,
    stream_key,
    stream_length,
)

from .redis_proxy import SeveringProxy
from .support import create_stream, settings_for


def _key(broker=None) -> str:
    run_id = f"test-{uuid.uuid4().hex}"
    if broker is not None:
        create_stream(broker.url, run_id)
    return stream_key(run_id)


def _line(seq: int, emitter: str = "island:0") -> str:
    record_type = "generation_end" if seq % 10 == 9 else "evaluation"
    return json.dumps({"type": record_type, "emitter": emitter, "seq": seq})


def _kind(line: str) -> RecordKind:
    return RecordKind.of(json.loads(line)["type"])


def _writer(url: str, key: str, **overrides) -> RedisStreamWriter:
    settings = {"buffer_records": 1000, "stall_seconds": 30.0, "socket_timeout": 5.0}
    settings.update(overrides)
    return RedisStreamWriter(url, key, **settings)


def _write(writer: RedisStreamWriter, lines: list[str]) -> None:
    for line in lines:
        writer.write(line, _kind(line))


def _entries(broker, key: str) -> list[dict[str, str]]:
    return [fields for _, fields in broker.client().xrange(key)]


def _data(broker, key: str) -> list[str]:
    return [fields["data"] for fields in _entries(broker, key)]


def _wait_for(predicate, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.02)


def test_records_land_in_order_with_their_kind(broker):
    key = _key(broker)
    lines = [_line(seq) for seq in range(500)]
    writer = _writer(broker.url, key)
    _write(writer, lines)
    writer.close()

    entries = _entries(broker, key)
    assert [fields["data"] for fields in entries] == lines
    assert [fields["kind"] for fields in entries] == [_kind(line).value for line in lines]
    assert all(set(fields) == {"kind", "data"} for fields in entries)
    assert writer.stats.written == 500


def test_a_full_batch_is_sent_without_waiting_for_its_timer(broker):
    key = _key(broker)
    client = broker.client()
    writer = _writer(broker.url, key, batch_seconds=30)
    _write(writer, [_line(seq) for seq in range(450)])

    _wait_for(lambda: client.xlen(key) == 400, timeout=10)
    time.sleep(0.3)
    assert client.xlen(key) == 400, "the last 50 wait for their batch to fill or its time to run out"
    writer.flush()
    assert client.xlen(key) == 450
    writer.close()


def test_a_partial_batch_is_sent_once_its_time_is_up(broker):
    key = _key(broker)
    client = broker.client()
    writer = _writer(broker.url, key, batch_seconds=0.15)
    _write(writer, [_line(seq) for seq in range(5)])

    _wait_for(lambda: client.xlen(key) == 5, timeout=5)
    writer.close()


def test_flush_returns_only_once_redis_has_acknowledged_everything(broker):
    key = _key(broker)
    writer = _writer(broker.url, key, batch_seconds=30)
    _write(writer, [_line(seq) for seq in range(1050)])
    writer.flush()
    assert broker.client().xlen(key) == 1050
    writer.close()


def test_writers_interleave_but_each_keeps_its_own_order(broker):
    """Islands share one stream; only each island's own order is promised."""
    key = _key(broker)
    writers = {f"island:{island}": _writer(broker.url, key) for island in range(4)}

    def produce(emitter: str) -> None:
        _write(writers[emitter], [_line(seq, emitter) for seq in range(2000)])
        writers[emitter].close()

    threads = [threading.Thread(target=produce, args=(emitter,)) for emitter in writers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    order: dict[str, list[int]] = {}
    emitters = []
    for data in _data(broker, key):
        record = json.loads(data)
        order.setdefault(record["emitter"], []).append(record["seq"])
        emitters.append(record["emitter"])
    assert order == {emitter: list(range(2000)) for emitter in writers}
    switches = sum(1 for a, b in zip(emitters, emitters[1:]) if a != b)
    assert switches > len(writers), "the writers should have interleaved"


def test_the_producer_waits_while_redis_is_paused_and_nothing_is_lost(broker):
    key = _key(broker)
    client = broker.client()
    lines = [_line(seq) for seq in range(1000)]
    writer = _writer(broker.url, key, buffer_records=50, socket_timeout=10)
    handed_over = [0]

    def produce() -> None:
        for line in lines:
            writer.write(line, _kind(line))
            handed_over[0] += 1

    client.client_pause(1500, all=False)
    try:
        producer = threading.Thread(target=produce)
        producer.start()
        time.sleep(0.75)
        assert client.xlen(key) == 0
        assert handed_over[0] <= 50 + 200 + 1, "the producer must wait, not run ahead or drop"
    finally:
        producer.join(timeout=30)
        client.client_unpause()
    writer.close()

    assert _data(broker, key) == lines


def test_a_batch_held_past_the_socket_timeout_lands_once(broker):
    """Each timeout leaves a batch queued behind the pause; none of those copies may run."""
    key = _key(broker)
    client = broker.client()
    lines = [_line(seq) for seq in range(300)]
    writer = _writer(broker.url, key, socket_timeout=0.5)

    client.client_pause(2500, all=False)
    try:
        _write(writer, lines)
        writer.flush()
    finally:
        client.client_unpause()
    writer.close()

    assert _data(broker, key) == lines
    assert writer.stats.errors >= 1, "the pause should have timed the writer out at least once"


def test_a_batch_whose_reply_is_lost_after_redis_ran_it_is_not_sent_again(broker):
    proxy = SeveringProxy(broker.port)
    key = _key(broker)
    lines = [_line(seq) for seq in range(20)]
    writer = _writer(f"redis://127.0.0.1:{proxy.port}/0", key, batch_seconds=30)
    try:
        _write(writer, lines[:10])
        writer.flush()
        proxy.lose_next_reply()
        _write(writer, lines[10:])
        writer.flush()
        writer.close()
    finally:
        proxy.close()

    assert _data(broker, key) == lines
    assert proxy.transactions_forwarded == 2, "the writer should have found the batch, not resent it"
    assert writer.stats.errors >= 1


def test_a_batch_lost_before_redis_received_it_is_sent_again(broker):
    proxy = SeveringProxy(broker.port)
    key = _key(broker)
    lines = [_line(seq) for seq in range(20)]
    writer = _writer(f"redis://127.0.0.1:{proxy.port}/0", key, batch_seconds=30)
    try:
        _write(writer, lines[:10])
        writer.flush()
        proxy.lose_next_request()
        _write(writer, lines[10:])
        writer.flush()
        writer.close()
    finally:
        proxy.close()

    assert _data(broker, key) == lines
    assert proxy.transactions_forwarded == 2, "the dropped batch was never forwarded; its resend was"
    assert writer.stats.errors >= 1


def test_a_batch_stranded_on_a_silent_connection_never_runs_late(broker):
    """Redis keeps a partitioned connection, and the batch it holds, until something kills it."""
    proxy = SeveringProxy(broker.port)
    key = _key(broker)
    client = broker.client()
    lines = [_line(seq) for seq in range(20)]
    writer = _writer(f"redis://127.0.0.1:{proxy.port}/0", key, socket_timeout=0.5, batch_seconds=30)
    try:
        _write(writer, lines[:10])
        writer.flush()
        client.client_pause(2500, all=False)
        try:
            proxy.strand_next()
            _write(writer, lines[10:])
            writer.flush()
        finally:
            client.client_unpause()
        writer.close()
        time.sleep(0.5)  # long enough for a stranded copy, had it survived, to run
    finally:
        proxy.close()

    assert _data(broker, key) == lines
    assert writer.stats.errors >= 1


def test_out_of_memory_is_retried_until_it_clears(broker):
    """Memory can come back, as finished runs' streams are deleted."""
    key = _key(broker)
    client = broker.client()
    lines = [_line(seq) for seq in range(10)]
    client.config_set("maxmemory", 1)
    try:
        writer = _writer(broker.url, key)
        _write(writer, lines)
        time.sleep(1.0)
        assert client.xlen(key) == 0
        assert "OutOfMemoryError" in (writer.stats.last_error or "")
    finally:
        client.config_set("maxmemory", 0)
    writer.flush()
    writer.close()
    assert _data(broker, key) == lines


def test_out_of_memory_that_outlasts_the_stall_threshold_fails_the_writer(broker):
    key = _key(broker)
    client = broker.client()
    client.config_set("maxmemory", 1)
    try:
        writer = _writer(broker.url, key, stall_seconds=1)
        writer.write(_line(0), RecordKind.ROW)
        with pytest.raises(BrokerError, match=r"no record reached Redis stream .* for 1 s") as caught:
            writer.flush()
        assert "OutOfMemoryError" in str(caught.value)
        with pytest.raises(BrokerError):
            writer.write(_line(1), RecordKind.ROW)
    finally:
        client.config_set("maxmemory", 0)
    assert client.xlen(key) == 0


def test_a_refusal_that_cannot_clear_fails_the_writer_at_once(broker):
    key = _key(broker)
    broker.client().set(key, "not a stream")
    writer = _writer(broker.url, key)
    writer.write(_line(0), RecordKind.ROW)
    started = time.monotonic()
    with pytest.raises(BrokerError, match="WRONGTYPE"):
        writer.flush()
    assert time.monotonic() - started < 5, "a refusal that cannot clear must not wait for the stall"


def test_close_is_idempotent_and_the_writer_refuses_use_afterwards(broker):
    writer = _writer(broker.url, _key(broker))
    writer.close()
    writer.close()
    with pytest.raises(RuntimeError, match="closed"):
        writer.write(_line(0), RecordKind.ROW)
    with pytest.raises(RuntimeError, match="closed"):
        writer.flush()


def test_read_stream_yields_every_record_in_order(broker):
    key = _key(broker)
    lines = [_line(seq) for seq in range(2500)]
    writer = _writer(broker.url, key)
    _write(writer, lines)
    writer.close()
    assert [json.dumps(record) for record in read_stream(broker.url, key)] == lines


def test_read_stream_rejects_an_entry_filed_under_the_wrong_kind(broker):
    key = _key(broker)
    broker.client().xadd(key, {"kind": "event", "data": _line(0)})
    with pytest.raises(LogValidationError, match="kind 'event' on a 'evaluation' record"):
        list(read_stream(broker.url, key))


def test_read_stream_rejects_an_entry_with_other_fields(broker):
    key = _key(broker)
    broker.client().xadd(key, {"kind": "row", "data": _line(0), "extra": "x"})
    with pytest.raises(LogValidationError, match="expected kind and data"):
        list(read_stream(broker.url, key))


def test_stream_length_is_zero_for_a_stream_that_does_not_exist(broker):
    key = _key()
    assert stream_length(broker.url, key) == 0
    broker.client().xadd(key, {"kind": "row", "data": _line(0)})
    assert stream_length(broker.url, key) == 1


def test_ping_broker_returns_when_redis_answers(broker):
    ping_broker(broker.url, timeout=5)


def test_a_stream_that_does_not_exist_fails_the_writer_and_is_not_created(broker):
    key = _key()
    writer = _writer(broker.url, key)
    writer.write(_line(0), RecordKind.ROW)
    with pytest.raises(BrokerError, match="does not exist"):
        writer.flush()
    assert broker.client().exists(key) == 0


def test_a_used_run_id_is_refused_before_anything_is_written(run_broker):
    """A second run in one stream would break run_start-first for the backend's workers."""
    run_id = new_run_id()
    key = stream_key(run_id)
    client = run_broker.client()
    client.xadd(key, {"kind": "event", "data": '{"the first run": true}'})
    config = RunConfig(run_id=run_id)

    with pytest.raises(FileExistsError, match=f"has already been used: {key} holds 1 entries"):
        Master(config, settings_for(run_broker)).run()
    assert client.xlen(key) == 1
