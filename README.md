# Archipelago — Baseline dEA Integration

The Runner for Archipelago, an explainability platform for island-model evolutionary algorithms.
It is an HTTP service the Archipelago Backend calls to run five literature-standard EAs (GA, DE,
PSO, GP, ES) as an island model — a master container and one container per island for each run —
appending every evaluation, migration and summary record, live, to the Redis stream
`run:{run_id}:runner_logs` that the backend's Worker Pool reads.

## Quick start

The default Compose stack runs the dEA Runner against the Archipelago Backend's Redis. It builds
the Runner and island images. See [deployment and networking](docs/DEPLOYMENT.md) for Redis access.

```bash
cp .env.example .env                  # set REDIS_URL and RUNNER_BIND
docker compose up -d --build
curl -fsS http://172.17.0.1:9000/health  # with the example bind address and port
docker compose logs -f runner
```

Optional Runner settings such as `MAX_CONCURRENT_RUNS` and `RUN_TIME_LIMIT_SECONDS` go in
[the same `.env` file](docs/CONFIGURATION.md). Stop the Runner with `docker compose down`.

The API (all JSON; every error is `{"error": "<readable message>"}`):

| Endpoint | Does | Answers |
| --- | --- | --- |
| `GET /presets` | The presets and the overrides a run may set, with bounds | 200 |
| `POST /runs` `{run_id, preset, overrides}` | Starts a run (at most 2 at once, the rest queue) | 202 run · 422 · 409 · 503 |
| `GET /runs/{run_id}` | The run: `{run_id, state, error}`, state `queued` · `running` · `finished` · `failed` · `cancelled` | 200 · 404 · 503 |
| `POST /runs/{run_id}/cancel` | Cancels it; a running run winds down and its stream still ends with `run_end` | 202 · 200 · 404 · 503 |
| `GET /health` | Whether the Runner can reach Redis | 200 · 503 |

The Swagger UI at `http://172.17.0.1:9000/docs` documents every endpoint, status and body, and can
send requests; the OpenAPI document is `/openapi.json`.

[`docs/RUNNING.md`](docs/RUNNING.md) covers the rest: the API in detail, reading a run, running
the service on the host, and troubleshooting.

## Development hooks

Use uv to set up the development environment from `uv.lock`.
[Install uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --locked
uv run --locked pre-commit install --install-hooks
```

Ruff formats staged Python files. If it makes changes, review and stage them before retrying the
commit. Vulture scans the Runner packages and tests together on every commit so it can find code
that loses its last reference. Run both hooks across the checkout with
`uv run --locked pre-commit run --all-files`.
