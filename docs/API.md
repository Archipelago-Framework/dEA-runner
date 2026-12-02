# The Runner's API

The Archipelago Backend starts, follows and cancels runs over five HTTP endpoints; every run's
records go to the Redis stream `run:{run_id}:runner_logs` ([`LOGGING_FORMAT.md`](LOGGING_FORMAT.md)).
The Swagger UI at `/docs` shows the same document and sends real requests; the OpenAPI document is
`/openapi.json`.

---

## Conventions

* Every body is JSON. The Runner has no authentication: it must be reachable only from the
  backend's network (README, "Production").
* **`run_id`** is minted by the backend as `run-YYYYMMDDTHHMMSSZ-xxxxxxxx` (UTC timestamp, 8
  lowercase hex digits) and used verbatim in every record, container name and the stream key.
* **The run object** answers every request about a run: `{"run_id": …, "state": …, "error": …}`.
* **Every error response**, whatever its status, is `{"error": "<readable message>"}`, fit to show
  a user.

| `state` | Meaning | Terminal |
| --- | --- | --- |
| `queued` | Waiting for a slot: at most `MAX_CONCURRENT_RUNS` (2) run at once; the rest wait in arrival order | no |
| `running` | The run's containers are up and its records are streaming | no |
| `finished` | Ended normally: `run_end.termination_reason` is `completed` | yes |
| `failed` | Ended with an error (`error`), or stopped by the time limit (`time_limit`); `error` says why, as `run_end.error` does | yes |
| `cancelled` | Cancelled: `run_end.termination_reason` is `aborted`, or there is no stream if it was still queued | yes |

`error` is a string only when `state` is `failed`. A terminal state never changes.

```
POST /runs ──► queued ──(a slot frees)──► running ──► finished
                 │                           ├──────► failed      (error, or the time limit)
                 └──(cancel)──► cancelled ◄──┘(cancel, after the islands wind down)
```

---

## Behaviour

**Starting.** `POST /runs` answers at once: `queued`, or `running` when a slot was free. A run is a
preset plus at most the published overrides (bounds below); everything else comes from the preset.
`migration.enabled: false` runs a baseline without migration (the other migration keys then do not
matter), which with a `seed` repeats record for record. Checked in order: the body's shape,
`run_id`, the preset, each override's key, type and bounds, the whole configuration (`num_migrants`
below the per-island population, `interval` ≤ `target_generations`, a torus only with 6 islands),
then the container limit. Each failure is a 422 naming the problem and its numbers.

**Stagnation rounds.** Each preset exposes its limit in
`defaults["termination.stagnation_generations"]`. To choose a different number of consecutive
generations without improvement before an island stops, submit
`"overrides": {"termination.stagnation_generations": 40}`. The value must be a non-negative
integer; `0` disables stagnation stopping. Omit it to keep the preset's limit. Budget, target
fitness, generation cap and time limit still apply.

**Idempotency.** A repeat of a request — same `run_id`, same preset and overrides as sent, key
order ignored — answers the run's current state and starts nothing. The same `run_id` with
anything else is a 409. So is a `run_id` whose stream already exists in Redis when the Runner has no
record of it (it restarted): a retried request can never start a second run into an old stream.

**Following.** Poll `GET /runs/{run_id}` every 2 s. A 404 means the Runner knows no such run;
treat it as failed. A 503 means Redis is unreachable, so a run the Runner no longer remembers
cannot be looked up: retry, never treat it as failed.

**Cancelling.** `POST /runs/{run_id}/cancel` takes no body and is idempotent. A queued run is
cancelled at once (200) and never writes a stream. A running run winds down (202, `state` still
`running`): each island finishes its generation, then the stream ends with `run_end`
(`termination_reason: aborted`) and the state becomes `cancelled`, usually within seconds. A
terminal run is left as it is (200).

**The time limit.** Always on (`RUN_TIME_LIMIT_SECONDS`, an hour by default, at most a day): a run
still going is wound down the same way and ends with `run_end.termination_reason: time_limit` and
an `error` saying so. The backend treats that as a failure, and so does the API: `failed`, also
after a Runner restart. A hung island never says goodbye; the limit is what ends its run.

**Restarts.** Each run's master is its own container, so running runs survive a Runner restart:
the new Runner finds their masters by label and reports them `running` until they end, and an
exact repeat of their request still answers 202. Queued runs are lost: `GET` answers 404. A run
the Runner no longer remembers is answered from its stream's `run_end`.

**The stream.** `run_start` first, `run_end` last, nothing after it; each island's records in
`seq` order. `run_end.error` repeats why a run failed. The backend writes `abort` when `GET`
answers 404, or `failed` while the stream has no `run_end` (a Runner that lost Redis cannot write
one); the first terminator wins. The Runner looks past entries it did not write.

---

## Reference

The running service publishes request and response schemas at `/openapi.json`.
