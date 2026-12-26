# dEA-runner

**Archipelago** is an explainability platform for distributed (island-model) evolutionary algorithms.

This is the runner for Archipelago. The [backend](https://github.com/Archipelago-Framework/archipelago-backend) creates the Redis stream and submits a preset and any overrides to the runner service.

The master coordinates migration between islands. Each island runs one of five algorithms (GA, DE, PSO, ES or GP) against a benchmark in its own container. Backend workers read evaluations, migrations and summaries from the stream as the run progresses.

## Development

1. Clone the repository.

   ```bash
   git clone https://github.com/Archipelago-Framework/dEA-runner
   cd dEA-runner
   ```

2. Install the dependencies and pre-commit hooks.

   ```bash
   uv sync --locked
   uv run pre-commit install
   ```

3. Create your local `.env` from `.env.example`.

   ```bash
   cp .env.example .env
   ```

   If both services run on the same Linux host, use its Docker bridge address for `RUNNER_BIND` and the host in `REDIS_URL`. Use the backend's `REDIS_PASSWORD` in `REDIS_URL`. With the example address and port, set `ARCHIPELAGO_RUNNER_URL=http://172.17.0.1:9000` in the backend's `.env`.

4. Start the [backend](https://github.com/Archipelago-Framework/archipelago-backend), then build both images and start the runner.

   ```bash
   docker compose up -d --build
   ```

## Tests

Run the unit tests without Docker:

```bash
uv run pytest tests/unit
```

The integration tests build their own runner and island images and start temporary Redis and Valkey containers. Make sure no runs are active first, because the tests can take them over. Run the full suite on a Docker host with:

```bash
uv run pytest
```

## LICENSE

The project is licensed under the [MIT License](LICENSE).
