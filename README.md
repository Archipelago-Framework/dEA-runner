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
curl -fsS http://127.0.0.1:8000/health  # with the example bind address and port
docker compose logs -f runner
```

Optional Runner settings such as `MAX_CONCURRENT_RUNS` and `RUN_TIME_LIMIT_SECONDS` go in
[the same `.env` file](docs/CONFIGURATION.md). With the repository's Python dependencies installed,
the dummy backend can start a run, follow it to completion and validate its Redis stream.

```bash
python scripts/dummy_backend.py presets
python scripts/dummy_backend.py run DE_Sphere
python scripts/dummy_backend.py run GA_TSP_KroA100 --set evaluation_budget=250000 --set seed=7
python scripts/dummy_backend.py cancel <run id>
docker compose down
```

The API (all JSON; every error is `{"error": "<readable message>"}`):

| Endpoint | Does | Answers |
| --- | --- | --- |
| `GET /presets` | The presets and the overrides a run may set, with bounds | 200 |
| `POST /runs` `{run_id, preset, overrides}` | Starts a run (at most 2 at once, the rest queue) | 202 run · 422 · 409 · 503 |
| `GET /runs/{run_id}` | The run: `{run_id, state, error}`, state `queued` · `running` · `finished` · `failed` · `cancelled` | 200 · 404 · 503 |
| `POST /runs/{run_id}/cancel` | Cancels it; a running run winds down and its stream still ends with `run_end` | 202 · 200 · 404 · 503 |
| `GET /health` | Whether the Runner can reach Redis | 200 · 503 |

The Swagger UI at `http://127.0.0.1:8000/docs` documents every endpoint, status and body, and can
send requests; the OpenAPI document is `/openapi.json`.

[`docs/RUNNING.md`](docs/RUNNING.md) covers the rest: the API in detail, reading a run, running
the service on the host, debugging one island, and troubleshooting.
