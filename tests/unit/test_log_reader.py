from __future__ import annotations

import json

import pytest

from archipelago_logging import EventLogger, GenomeEncoding, GenomePolicy, IndividualIdMinter

from ..log_reader import CallbackSink, LogValidationError, validate_log


def _valid_records(evaluations: int) -> list[dict]:
    lines: list[str] = []
    sink = CallbackSink(lines.append)
    master = EventLogger("run-x", "master", sink)
    island0 = EventLogger("run-x", "island:0", sink, island_id=0)
    island1 = EventLogger("run-x", "island:1", sink, island_id=1)

    master.run_start(
        started_at="now",
        harness_version="0.2.0",
        algorithm="de",
        benchmark="sphere",
        num_islands=2,
        population_size=4,
        evaluation_budget=100,
        evaluation_budget_per_island=50,
        target_generations=10,
        max_generations=100,
        backend="docker",
        migration={},
        datasets={"benchmark": "sphere", "maximising": False},
        config={},
    )

    for island, logger in ((0, island0), (1, island1)):
        logger.island_start(
            algorithm="de",
            algorithm_params={},
            benchmark="sphere",
            genome_encoding="real_vector",
            benchmark_params={"name": "sphere"},
            generation=0,
            population_size=4,
            island_seed=island,
            hostname="h",
            pid=1,
        )

    policy = GenomePolicy()
    for island, logger in ((0, island0), (1, island1)):
        minter = IndividualIdMinter(island)
        for index in range(evaluations):
            logger.evaluation(
                individual_id=minter.mint(0),
                operator="init",
                fitness=float(index),
                generation=0,
                genome=policy.encode(GenomeEncoding.REAL_VECTOR, [float(index)]),
            )
    island0.migration_send(
        generation=1,
        migration_id="mig-00-01-000000",
        source_island=0,
        dest_island=1,
        source_generation=1,
        migrant_individual_ids=["i00-g000001-n000000000"],
        migrant_genome_hashes=["ab" * 16],
        migrant_fitnesses=[1.0],
        num_migrants=1,
        topology="ring",
        selection_policy="best",
        migration_interval=1,
    )
    island1.migration_arrive(
        generation=3,
        migration_id="mig-00-01-000000",
        source_island=0,
        dest_island=1,
        source_generation=1,
        dest_generation=3,
        origin_individual_ids=["i00-g000001-n000000000"],
        arrived_individual_ids=["i01-g000003-n000000009"],
        replacement_policy="worst",
        generational_drift=2,
        latency_seconds=0.25,
    )
    master.run_end(
        ended_at="now",
        termination_reason="completed",
        wallclock_seconds=1.0,
        islands_completed=2,
        islands_failed=0,
        total_evaluations=0,
        total_migration_events=2,
        total_migrants=2,
    )
    return [json.loads(line) for line in lines]


def _position(records: list[dict], record_type: str) -> int:
    return next(index for index, record in enumerate(records) if record["type"] == record_type)


def test_a_whole_log_is_accepted_and_counted():
    report = validate_log(_valid_records(evaluations=5))
    assert report["run_id"] == "run-x"
    assert report["islands"] == [0, 1]
    assert report["total_evaluations"] == report["counts"]["evaluation"] == 10
    assert report["evaluations_per_island"] == {0: 5, 1: 5}


def test_islands_may_interleave_with_each_other():
    records = _valid_records(evaluations=3)
    head, body, tail = records[:1], records[1:-1], records[-1:]
    island1 = [record for record in body if record["emitter"] == "island:1"]
    others = [record for record in body if record["emitter"] != "island:1"]
    assert validate_log(head + island1 + others + tail)["total_evaluations"] == 6


def _lose_an_evaluation(records: list[dict]) -> None:
    del records[_position(records, "evaluation") + 1]


def _repeat_an_evaluation(records: list[dict]) -> None:
    index = _position(records, "evaluation")
    records.insert(index, records[index])


def _swap_two_evaluations(records: list[dict]) -> None:
    index = _position(records, "evaluation")
    records[index], records[index + 1] = records[index + 1], records[index]


def _skip_an_eval_index(records: list[dict]) -> None:
    records[_position(records, "evaluation")]["eval_index"] += 1


def _start_with_an_island(records: list[dict]) -> None:
    records[0], records[1] = records[1], records[0]


def _drop_the_run_end(records: list[dict]) -> None:
    del records[-1]


def _lose_the_send_of_an_arrival(records: list[dict]) -> None:
    index = _position(records, "migration_send")
    emitter = records[index]["emitter"]
    del records[index]
    for record in records[index:]:
        if record["emitter"] == emitter:
            record["seq"] -= 1


def _misspell_a_field(records: list[dict]) -> None:
    records[1]["populaton_size"] = 5


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_lose_an_evaluation, "lost, repeated or reordered"),
        (_repeat_an_evaluation, "lost, repeated or reordered"),
        (_swap_two_evaluations, "lost, repeated or reordered"),
        (_skip_an_eval_index, "eval_index"),
        (_start_with_an_island, "first record is 'island_start'"),
        (_drop_the_run_end, "expected exactly one run_end"),
        (_lose_the_send_of_an_arrival, "migration_arrive without migration_send"),
        (_misspell_a_field, "(?s)record 2: invalid 'island_start'.*populaton_size"),
        (list.clear, "empty log"),
    ],
)
def test_a_damaged_log_is_rejected(damage, message):
    records = _valid_records(evaluations=3)
    damage(records)
    with pytest.raises(LogValidationError, match=message):
        validate_log(records)
