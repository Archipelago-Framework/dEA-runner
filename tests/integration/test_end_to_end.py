"""Full runs through the real master, real island containers and real sockets."""

from __future__ import annotations

import pytest

from archipelago_logging import (
    EvaluationEvent,
    EventType,
    join_migration_edges,
    new_run_id,
    parse_individual_id,
    parse_records,
    validate_log,
)
from orchestrator.config import RunConfig
from orchestrator.master import Master, RunSummary
from orchestrator.redis_stream import read_stream, stream_key

from .support import TEST_ISLAND_IMAGE, Broker, create_stream, settings_for

pytestmark = [
    pytest.mark.usefixtures("island_image"),
]


def _config(**overrides) -> RunConfig:
    base = {
        "run_id": new_run_id(),
        "algorithm": "de",
        "benchmark": "sphere",
        "benchmark_params": {"dimension": 5},
        "evaluation_budget": 480,
        "target_generations": 8,
        "num_islands": 4,
        "termination": {"stagnation_generations": 0, "max_generations": 100},
        "migration": {
            "topology": "ring",
            "interval": 2,
            "num_migrants": 2,
            "selection": "best",
            "replacement": "worst",
        },
    }
    mergeable = {"migration", "logging", "termination"}
    for key, value in overrides.items():
        if key in mergeable and isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return RunConfig(**base)


def _run(config: RunConfig, broker: Broker) -> tuple[RunSummary, list[dict]]:
    """Run to completion, then read back every record the run appended, in stream order."""
    create_stream(broker.url, config.run_id)
    summary = Master(config, settings_for(broker)).run()
    return summary, list(read_stream(broker.url, summary.stream_key))


def _evaluations(records: list[dict]) -> list[EvaluationEvent]:
    return [event for event in parse_records(records) if isinstance(event, EvaluationEvent)]


@pytest.fixture(scope="module")
def completed_run(run_broker):
    """One shared run; the assertions below all read the same records."""
    config = _config()
    summary, records = _run(config, run_broker)
    return summary, config, records


def test_run_completes_with_every_island_finishing(completed_run):
    summary, config, _ = completed_run
    assert summary.islands_completed == config.num_islands
    assert summary.islands_failed == 0
    assert summary.termination_reason == "completed"


def test_every_island_reports_its_result_in_its_goodbye(completed_run):
    """No result files: each island hands the master its result over the control channel."""
    summary, config, records = completed_run
    assert summary.stream_key == stream_key(summary.run_id)
    island_ends = {record["island_id"]: record for record in records if record["type"] == "island_end"}
    assert [result["island_id"] for result in summary.island_results] == list(range(config.num_islands))
    for result in summary.island_results:
        assert result["error"] is None
        assert result["evaluations_total"] == island_ends[result["island_id"]]["evaluations_total"]
        assert result["termination_reason"] == island_ends[result["island_id"]]["termination_reason"]


def test_a_run_writes_no_files(tmp_path, run_broker, monkeypatch):
    """Everything about a run is in its stream; nothing lands where the master runs."""
    monkeypatch.chdir(tmp_path)
    summary, records = _run(_config(evaluation_budget=240), run_broker)
    assert summary.islands_failed == 0
    assert records[-1]["type"] == "run_end"
    assert list(tmp_path.iterdir()) == []


def test_run_and_island_evaluation_budgets(completed_run):
    summary, config, _ = completed_run
    assert 0.85 * config.evaluation_budget <= summary.total_evaluations <= config.evaluation_budget
    for entry in summary.per_island.values():
        assert entry["evaluations"] <= config.budget_per_island()
        assert entry["termination_reason"] != "stagnation"


def test_the_stream_satisfies_the_schema_contract(completed_run):
    summary, config, records = completed_run
    report = validate_log(records)
    assert report["run_id"] == summary.run_id
    assert report["islands"] == list(range(config.num_islands))
    assert set(report["evaluations_per_island"]) == set(report["islands"])
    assert report["total_evaluations"] == summary.total_evaluations
    assert records[-1]["type"] == "run_end"
    for required in (
        EventType.RUN_START.value,
        EventType.ISLAND_START.value,
        EventType.EVALUATION.value,
        EventType.GENERATION_END.value,
        EventType.ISLAND_END.value,
        EventType.RUN_END.value,
    ):
        assert report["counts"].get(required, 0) > 0, required


def test_run_start_carries_the_config_and_the_budget_plan(completed_run):
    _, config, records = completed_run
    first = records[0]
    assert first["datasets"]["benchmark"] == config.benchmark
    assert first["datasets"]["domain"] == "continuous"
    assert first["config"]["algorithm"] == config.algorithm
    assert first["evaluation_budget"] == config.evaluation_budget
    assert first["evaluation_budget_per_island"] == config.budget_per_island()
    assert first["population_size"] == config.resolved_population_size()
    runtime = first["config"]["_runtime"]
    assert runtime["budget_plan"]["population_size_source"] == "derived"
    assert first["backend"] == "docker"
    assert runtime["backend"]["image"] == runtime["settings"]["island_image"] == TEST_ISLAND_IMAGE
    assert runtime["backend"]["network"] == "host"
    assert runtime["advertise_host"] == "127.0.0.1"
    assert runtime["settings"]["heartbeat_seconds"] == 0.5
    assert first["migration"]["neighbours_out"]["0"] == [1]


def test_evaluation_records_carry_complete_trajectory_provenance(completed_run):
    _, _, records = completed_run
    evaluations = _evaluations(records)
    assert evaluations

    known_ids = {event.individual_id for event in evaluations}
    for event in evaluations:
        assert event.genome_hash
        assert event.operator
        assert parse_individual_id(event.individual_id).island_id == event.island_id

        for parent in event.parent_ids:
            assert parent in known_ids, f"unlogged parent {parent}"


def test_initial_individuals_are_the_only_parentless_ones(completed_run):
    _, config, records = completed_run
    evaluations = _evaluations(records)
    parentless = [event for event in evaluations if not event.parent_ids]
    assert all(event.operator == "init" for event in parentless)
    assert len(parentless) == config.resolved_population_size() * config.num_islands


def test_migration_edges_reconstruct_and_respect_the_topology(completed_run):
    _, config, records = completed_run
    edges = join_migration_edges(parse_records(records))
    for edge in edges:
        assert edge.dest_island == (edge.source_island + 1) % config.num_islands
        assert edge.send.num_migrants > 0

    delivered = [edge for edge in edges if edge.delivered]
    assert delivered, "at least some migrants must have been integrated"
    for edge in delivered:
        assert edge.arrive.origin_individual_ids == edge.send.migrant_individual_ids
        assert len(edge.arrive.arrived_individual_ids) == len(edge.send.migrant_individual_ids)
        assert edge.latency_seconds is not None


def test_a_migrant_arrival_is_evaluated_on_its_destination_island(completed_run):
    """The cross-island link: a new id here, with origin_individual_id pointing home."""
    _, _, records = completed_run
    arrivals = [event for event in _evaluations(records) if event.operator == "migration_arrival"]
    assert arrivals
    for event in arrivals:
        assert event.origin_island != event.island_id
        assert event.origin_individual_id
        assert parse_individual_id(event.individual_id).island_id == event.island_id
        assert parse_individual_id(event.origin_individual_id).island_id == event.origin_island


def test_generation_end_summaries_are_complete_and_consistent(completed_run):
    _, config, records = completed_run
    per_island: dict[int, list[dict]] = {}
    for record in records:
        if record["type"] == "generation_end":
            per_island.setdefault(record["island_id"], []).append(record)

    assert set(per_island) == set(range(config.num_islands))
    for records in per_island.values():
        assert [record["generation"] for record in records] == list(range(len(records)))
        for record in records:
            assert record["best_fitness"] <= record["mean_fitness"] <= record["worst_fitness"]
            assert record["diversity_metric"]
            assert record["population_size"] == config.resolved_population_size()
            assert record["generations_since_improvement"] >= 0
        best_so_far = [record["best_so_far_fitness"] for record in records]
        assert all(later <= earlier + 1e-12 for earlier, later in zip(best_so_far, best_so_far[1:]))
        counters = [record["generations_since_improvement"] for record in records]
        assert counters[0] == 0
        assert all(later in (0, earlier + 1) for earlier, later in zip(counters, counters[1:]))


def test_island_end_and_run_end_agree(completed_run):
    _, config, records = completed_run
    island_ends = {record["island_id"]: record for record in records if record["type"] == "island_end"}
    run_end = next(record for record in records if record["type"] == "run_end")

    assert set(island_ends) == set(range(config.num_islands))
    assert run_end["total_evaluations"] == sum(record["evaluations_total"] for record in island_ends.values())
    assert run_end["global_best_fitness"] == min(record["best_fitness"] for record in island_ends.values())


def _per_island_best(records: list[dict]) -> dict[int, float]:
    return {record["island_id"]: record["best_fitness"] for record in records if record["type"] == "island_end"}


def test_unseeded_runs_share_a_dataset_but_draw_fresh_island_seeds(completed_run, run_broker):
    _, _, first = completed_run
    _, second = _run(_config(), run_broker)
    assert first[0]["datasets"] == second[0]["datasets"]
    seeds = [{r["island_seed"] for r in records if r["type"] == "island_start"} for records in (first, second)]
    assert seeds[0] and seeds[1] and seeds[0].isdisjoint(seeds[1])


_TIMING_FIELDS = {
    "run_id",
    "t_wall",
    "t_mono_ns",
    "wallclock_seconds",
    "node_id",
    "container_id",
    "hostname",
    "pid",
    "clock_offset_ns",
    "clock_offset_rtt_ns",
    "control_channel",
}
"""Fields that record when, where and over what a record was produced, which no seed can pin.
``island_end.control_channel`` is transport health: its count of records Redis had acknowledged is
a snapshot of the writer's thread, so two seeded runs can differ there (seen once in a full run)."""


def _evaluations_by_island(records: list[dict]) -> dict[int, list[dict]]:
    """Each island's evaluation records in its own order, minus identifiers and timestamps."""
    return _events_by_island(records, "evaluation")


def _events_by_island(records: list[dict], event_type: str) -> dict[int, list[dict]]:
    found: dict[int, list[dict]] = {}
    for record in records:
        if record["type"] == event_type and record.get("island_id") is not None:
            found.setdefault(record["island_id"], []).append({key: value for key, value in record.items() if key not in _TIMING_FIELDS})
    return found


@pytest.mark.parametrize(
    ("algorithm", "benchmark", "benchmark_params", "algorithm_params"),
    [
        ("de", "sphere", {"dimension": 5}, {}),
        ("pso", "ackley", {"dimension": 5}, {}),
        ("es", "sphere", {"dimension": 5}, {"offspring_per_parent": 3}),
        ("gp", "nguyen7", {}, {}),
        ("ga", "tsp", {"instance_file": "benchmarks/data/tsp/eil51.tsp"}, {}),
        (
            "ga",
            "knapsack",
            {"instance_file": "benchmarks/data/knapsack/uncorrelated_n100_R1000.kp"},
            {},
        ),
    ],
)
def test_a_seeded_run_without_migration_repeats_exactly(
    run_broker,
    algorithm,
    benchmark,
    benchmark_params,
    algorithm_params,
):
    """The seed's guarantee: same seed, same evaluations, record for record."""
    runs = []
    for _ in range(2):
        config = _config(
            algorithm=algorithm,
            algorithm_params=algorithm_params,
            benchmark=benchmark,
            benchmark_params=benchmark_params,
            evaluation_budget=600,
            target_generations=6,
            migration={"enabled": False},
            seed=20261026,
        )
        summary, records = _run(config, run_broker)
        assert summary.islands_completed == config.num_islands
        assert not any(event["type"] in ("migration_send", "migration_arrive") for event in records)
        runs.append(records)

    first, second = runs
    assert _evaluations_by_island(first) == _evaluations_by_island(second)
    assert _events_by_island(first, "generation_end") == _events_by_island(second, "generation_end")
    assert _events_by_island(first, "island_end") == _events_by_island(second, "island_end")


def test_a_seeded_run_with_migration_repeats_until_migrants_arrive(run_broker):
    """Islands are asynchronous, so arrivals land on timing-dependent generations.

    What a seed still pins: every island's seed, and everything before the first
    migrant can have arrived -- generation 0 is the part that is guaranteed.
    """
    runs = [_run(_config(seed=7), run_broker)[1] for _ in range(2)]
    starts = [_events_by_island(records, "island_start") for records in runs]
    seeds = [{island: records[0]["island_seed"] for island, records in found.items()} for found in starts]
    assert seeds[0] == seeds[1]
    assert len(set(seeds[0].values())) == len(seeds[0]), "each island gets its own stream"

    initial = [
        {island: [row for row in rows if row["generation"] == 0] for island, rows in _evaluations_by_island(records).items()} for records in runs
    ]
    assert initial[0] == initial[1]
    assert len({rows[0]["genome_hash"] for rows in initial[0].values()}) == len(seeds[0])


def test_different_seeds_give_different_runs(run_broker):
    results = [
        _per_island_best(
            _run(
                _config(seed=seed, migration={"enabled": False}),
                run_broker,
            )[1]
        )
        for seed in (1, 2)
    ]
    assert results[0] != results[1]


def test_stagnation_stops_an_island_before_its_budget_is_spent(run_broker):
    """The intended stopping condition: a converged island stops adding rows."""
    config = _config(
        benchmark="sphere",
        benchmark_params={"dimension": 2},
        evaluation_budget=20_000,
        target_generations=500,
        termination={"stagnation_generations": 3, "max_generations": 2000},
        migration={"enabled": False, "interval": 1},
    )
    summary, records = _run(config, run_broker)

    reasons = {entry["termination_reason"] for entry in summary.per_island.values()}
    assert "stagnation" in reasons
    assert summary.total_evaluations < config.evaluation_budget

    ends = [r for r in records if r["type"] == "island_end"]
    stagnated = [r for r in ends if r["termination_reason"] == "stagnation"]
    assert stagnated
    for record in stagnated:
        assert record["generations_since_improvement"] >= 3


@pytest.mark.parametrize(
    ("algorithm", "benchmark", "benchmark_params", "algorithm_params"),
    [
        ("pso", "ackley", {"dimension": 5}, {}),
        ("es", "sphere", {"dimension": 5}, {"offspring_per_parent": 3}),
        ("gp", "nguyen7", {}, {}),
        ("ga", "tsp", {"instance_file": "benchmarks/data/tsp/eil51.tsp"}, {}),
        ("ga", "tsp", {"instance_file": "benchmarks/data/tsp/berlin52.tsp"}, {}),
        (
            "ga",
            "knapsack",
            {"instance_file": "benchmarks/data/knapsack/uncorrelated_n100_R1000.kp"},
            {},
        ),
        (
            "ga",
            "knapsack",
            {"instance_file": "benchmarks/data/knapsack/weakly_correlated_n100_R1000.kp"},
            {},
        ),
        ("gp", "yacht", {}, {}),
    ],
)
def test_every_algorithm_runs_distributed_and_logs_validly(
    run_broker,
    algorithm,
    benchmark,
    benchmark_params,
    algorithm_params,
):
    config = _config(
        algorithm=algorithm,
        algorithm_params=algorithm_params,
        benchmark=benchmark,
        benchmark_params=benchmark_params,
        evaluation_budget=600,
        target_generations=6,
    )
    summary, records = _run(config, run_broker)
    assert summary.islands_failed == 0
    report = validate_log(records)
    assert report["counts"]["evaluation"] > 0
    encodings = {event.genome_encoding for event in _evaluations(records)}
    assert len(encodings) == 1, "one island algorithm produces one genome encoding"
    assert summary.total_evaluations <= config.evaluation_budget


def test_a_supplied_run_id_is_used_everywhere(run_broker):
    from orchestrator.backends import DockerBackend

    supplied = "run-20261026T120000Z-feedf00d"
    summary, records = _run(_config(run_id=supplied), run_broker)

    assert summary.run_id == supplied
    assert summary.stream_key == f"run:{supplied}:runner_logs"
    assert {record["run_id"] for record in records} == {supplied}
    starts = [record for record in records if record["type"] == "island_start"]
    assert len(starts) == 4
    for record in starts:
        assert record["node_id"] == record["container_id"] == DockerBackend.container_name(supplied, record["island_id"])
    containers = {record["container_id"] for record in starts}
    assert len(containers) == 4
    assert all("feedf00d" in name for name in containers)


def test_containers_are_removed_after_the_run(completed_run):
    import docker

    summary, _, _ = completed_run
    client = docker.from_env()
    assert not client.containers.list(all=True, filters={"label": f"archipelago.run_id={summary.run_id}"})


def test_a_missing_island_image_fails_with_an_actionable_message(run_broker):
    """Images are built before runs start (compose builds both); the Runner never builds one."""
    from orchestrator.backends import DockerUnavailable

    settings = settings_for(run_broker, island_image="archipelago-does-not-exist:latest")
    config = _config()
    create_stream(run_broker.url, config.run_id)
    with pytest.raises(DockerUnavailable, match="not found. Build it with:  docker build"):
        Master(config, settings).run()
    # It failed before run_start, so nothing at all reaches the stream: no diagnostics either.
    assert run_broker.client().xlen(stream_key(config.run_id)) == 0
