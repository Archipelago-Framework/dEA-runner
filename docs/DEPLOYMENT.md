# Deploying the Runner

The Runner is deployed as one container (`docker-compose.yml`) on a Docker host. For every
run it starts a master container, and the master one container per island, through the host's
Docker socket. The Runner connects to Redis managed by the Archipelago Backend.

---

## What the host needs

| | |
| --- | --- |
| Docker | Engine and the Compose plugin (tested with Engine 29.8 and Compose 5.5). The Runner mounts the socket at `/var/run/docker.sock`. |
| Images | `archipelago-runner` and `archipelago-island`, built on the host by `up --build` using Python base images and dependencies pinned in `uv.lock`. |
| CPU | One core per island keeps an island at full speed: two runs of 5–6 islands use 10–12. Fewer cores only make runs slower. `ISLAND_CPUS` (1.0) caps each island. |
| Memory | About 0.3 GB per running run on the Runner's side. `ISLAND_MEMORY` (2 GB) caps each island. |
| Network | The Runner reaches Redis at `REDIS_URL`. The backend reaches the Runner's port at `RUNNER_BIND`. |

**Redis** (the backend's) must have `maxmemory-policy noeviction`, no `MAXLEN` on the streams, a
password, and about 0.8 GB free for runner streams. Two concurrent runs at the 250,000-evaluation
cap hold about 650 MB, plus memory for Redis clients. The backend expires each stream once
processed. A restricted ACL user needs `PING`, `XADD`, `XLEN`, `XRANGE`, `XREVRANGE`,
`CLIENT ID` and `CLIENT KILL`.

---

## Deploying

```bash
git clone git@github.com:FYP-Archipelago/baseline-dEA.git && cd baseline-dEA
git checkout <the commit or tag to deploy>
cp .env.example .env        # REDIS_URL, RUNNER_BIND; optional settings below them
docker compose up -d --build
```

Compose reads `.env` automatically. With both projects on the same Linux host and the backend's
Redis published on port 6379, the example uses the host's Docker bridge address for Redis and
port 9000 for the Runner. Set the backend's `ARCHIPELAGO_RUNNER_URL` to
`http://172.17.0.1:9000` if that is your bridge address. The backend's `GET /health` reports
`"ready": true` once it can reach the Runner, Redis and PostgreSQL.

For an alternative setup using Docker service names, see the
[shared-network setup](RUNNING.md#with-the-archipelago-backend).

Then check it, from a machine that can reach `RUNNER_BIND`:

```bash
curl -s http://<RUNNER_BIND>:<RUNNER_PORT>/health    # {"status":"ok"}: up, and Redis answers
```

Then submit a short run and poll its status until it reaches `finished`. The run's Redis stream
should end with `run_end`. See [starting a run](RUNNING.md#starting-runs) and
[reading its stream](RUNNING.md#reading-a-run).

---

## Operating it

```bash
docker compose ps
docker compose logs -f runner    # requests, queue errors
docker ps --filter label=app=archipelago                  # every master and island now running
docker logs archipelago-<last 8 hex of the run id>-master # one run's master, while it runs
```

* **A run's state** is `GET /runs/{run_id}`. Its master and islands are removed when it ends; its
  records stay in Redis.
* **The Runner restarts itself** (`unless-stopped`), and a restarted Runner keeps the runs that were
  running. Runs still queued are lost; the backend sees 404 for them and fails them.
* **Logs** are capped at 5 × 10 MB for the Runner. Masters and islands are removed with their run,
  so their logs go with them; a failed island's last 40 lines are kept in the stream.
* **Orphans** appear only if a master is killed from outside (the Runner removes what a dead master
  leaves when it notices): `docker ps -a --filter label=archipelago.run_id=<run id>`.
* **Disk:** old images after upgrades, `docker image prune`.

---

## Upgrading and rolling back

```bash
git fetch && git checkout <new commit or tag>
docker compose up -d --build
```

This rebuilds both images and replaces the Runner's container. Runs already running carry on, on
the code they started with, and the new Runner adopts them; new runs use the new images. **Queued
runs are lost**, so upgrade when the backend has none waiting. Rolling back is the same with the
previous commit. The record format is not versioned: change it only in step with the backend.

---

## Stopping

```bash
docker compose down
```

This stops the Runner only. Running masters are independent containers: they finish their runs
and end their streams normally, and the next Runner to start finds whatever is still running.
While they run, `down` cannot remove the project's network (the masters are on it) and says so; it
goes with the next `down` once they have finished. To
stop the runs too, cancel each through the API first, which winds it down cleanly to `run_end`
(`aborted`). Removing their containers by force (`docker rm -f`) ends them without a `run_end`, and
the backend's `abort` then has to end each stream.

---

## Security

* **The Docker socket** gives the Runner, and every master, root on the host. Run nothing else on
  that host that you would not trust it with.
* **No authentication:** anyone who reaches the Runner's port can start and cancel runs. Bind it
  (`RUNNER_BIND`) to `127.0.0.1` or a private address; ufw does not filter ports Docker publishes.
* **The Redis password** is in `.env` (gitignored) and in the environment of the Runner, the
  masters and the islands, readable with `docker inspect` by anyone with Docker access. It never
  reaches a record: `run_start` carries the settings with it redacted.
* **Islands run as an unprivileged user** (uid 1000) with no socket; the Runner and the masters run
  as root, to reach the socket.

---

## Before going live

- [ ] `.env`: `REDIS_URL` with the backend's password; `RUNNER_BIND` a private address
- [ ] Redis: `noeviction`, ~1.5 GB free, the ACL commands above if it uses a restricted user
- [ ] From the Runner's host, Redis answers (`/health` is `ok`); from the backend's host, the
      Runner's port answers
- [ ] A short run reaches `finished` and its Redis stream ends with `run_end`
- [ ] The backend's `GET /health` reports `"ready": true`
