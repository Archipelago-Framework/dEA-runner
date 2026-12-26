from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Iterable, Iterator

import redis

from archipelago_logging import BaseEvent, EventType, RecordKind, Sink
from archipelago_logging.events import EVENT_MODELS


def new_run_id() -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"run-{stamp}-{os.urandom(4).hex()}"


class CallbackSink(Sink):
    def __init__(self, callback: Callable[[str], None]) -> None:
        super().__init__()
        self._callback = callback

    def write(self, line: str, kind: RecordKind) -> None:
        self._callback(line)
        self.stats.written += 1


class LogValidationError(Exception):
    pass


def parse_event(record: dict[str, Any]) -> BaseEvent:
    return EVENT_MODELS[record["type"]].model_validate(record)


# Any lost, repeated or reordered record breaks its emitter's seq, which must arrive as exactly 0, 1, 2, ...
def validate_log(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    next_seq: dict[str, int] = {}
    next_eval_index: dict[int, int] = {}
    islands: set[int] = set()
    run_ids: set[str] = set()
    send_ids: set[str] = set()
    arrive_ids: set[str] = set()
    first_type: str | None = None

    for number, record in enumerate(records, start=1):
        try:
            event = parse_event(record)
        except (KeyError, ValueError) as exc:
            raise LogValidationError(f"record {number}: invalid {record.get('type')!r}: {exc}") from exc

        if first_type is None:
            first_type = event.type
        counts[event.type] = counts.get(event.type, 0) + 1
        run_ids.add(event.run_id)

        expected = next_seq.get(event.emitter, 0)
        if event.seq != expected:
            raise LogValidationError(
                f"record {number}: {event.emitter} sent seq {event.seq} where {expected} was "
                "due; its records were lost, repeated or reordered in transit"
            )
        next_seq[event.emitter] = expected + 1
        if event.emitter.startswith("island:"):
            islands.add(event.island_id)

        if event.type == EventType.EVALUATION.value:
            island = event.island_id
            expected_index = next_eval_index.get(island, 0)
            if event.eval_index != expected_index:
                raise LogValidationError(f"record {number}: island {island} sent eval_index {event.eval_index} where {expected_index} was due")
            next_eval_index[island] = expected_index + 1
        elif event.type == EventType.MIGRATION_SEND.value:
            send_ids.add(event.migration_id)
        elif event.type == EventType.MIGRATION_ARRIVE.value:
            arrive_ids.add(event.migration_id)

    if first_type is None:
        raise LogValidationError("empty log")
    if len(run_ids) != 1:
        raise LogValidationError(f"log mixes {len(run_ids)} run ids: {sorted(run_ids)}")
    if counts.get(EventType.RUN_START.value, 0) != 1:
        raise LogValidationError(f"expected exactly one run_start, found {counts.get(EventType.RUN_START.value, 0)}")
    if first_type != EventType.RUN_START.value:
        raise LogValidationError(f"first record is {first_type!r}, expected 'run_start'")
    if counts.get(EventType.RUN_END.value, 0) != 1:
        raise LogValidationError(f"expected exactly one run_end, found {counts.get(EventType.RUN_END.value, 0)}")
    orphans = arrive_ids - send_ids
    if orphans:
        raise LogValidationError(f"{len(orphans)} migration_arrive without migration_send: {sorted(orphans)[:5]}")

    return {
        "run_id": next(iter(run_ids)),
        "counts": counts,
        "islands": sorted(islands),
        "evaluations_per_island": dict(sorted(next_eval_index.items())),
        "total_evaluations": counts.get(EventType.EVALUATION.value, 0),
    }


def read_stream(url: str, key: str) -> Iterator[dict[str, Any]]:
    client = redis.Redis.from_url(url, decode_responses=True)
    try:
        start = "-"
        while True:
            entries = client.xrange(key, start, "+", count=1000)
            for entry_id, fields in entries:
                if set(fields) != {"kind", "data"}:
                    raise LogValidationError(f"entry {entry_id}: fields {sorted(fields)}, expected kind and data")
                record = json.loads(fields["data"])
                expected = RecordKind.of(record.get("type", "")).value
                if fields["kind"] != expected:
                    raise LogValidationError(f"entry {entry_id}: kind {fields['kind']!r} on a {record.get('type')!r} record, expected {expected!r}")
                yield record
            if len(entries) < 1000:
                return
            start = f"({entries[-1][0]}"
    finally:
        client.close()
