import json
from types import SimpleNamespace

import numpy as np

from algorithms.base import Individual
from archipelago_logging import CallbackSink, new_run_id
from orchestrator import island_runner
from orchestrator.config import MigrationConfig, RunConfig
from orchestrator.settings import ServiceSettings


def test_migration_receipt_records_the_leader_immediately_before_each_delivery(
    monkeypatch, captured_lines
):
    monkeypatch.setattr(
        island_runner,
        "RedisStreamWriter",
        lambda *args, **kwargs: CallbackSink(captured_lines.append),
    )
    config = RunConfig(
        run_id=new_run_id(),
        algorithm="de",
        seed=7,
        benchmark="sphere",
        benchmark_params={"dimension": 2},
        population_size=6,
        num_islands=4,
        evaluation_budget=200,
        migration=MigrationConfig(num_migrants=1, replacement="worst"),
    )
    runner = island_runner.IslandRunner(config, ServiceSettings(), 0, config.run_id)
    population = runner.ctx.evaluate_all(
        Individual(np.full(2, point)) for point in (2.0, 3.0, 4.0)
    )
    original_leader = population[0].individual_id
    deliveries = [
        {
            "migration_id": f"delivery-{index}",
            "source_island": 3,
            "source_generation": 1,
            "individual_ids": ["source"],
            "migrants": [{"genome": [point, point], "individual_id": "source"}],
        }
        for index, point in enumerate((1.0, 0.5))
    ]
    runner.control = SimpleNamespace(poll=lambda generation: deliveries)
    runner.ctx.generation = 1
    assert runner._collect_migrants(population, 1) == 2

    first, second = [
        event
        for line in captured_lines
        if (event := json.loads(line))["type"] == "migration_arrive"
    ]
    assert first["pre_migration_best_individual_id"] == original_leader
    assert (
        second["pre_migration_best_individual_id"] == first["arrived_individual_ids"][0]
    )
    assert first["arrived_individual_ids"] != second["arrived_individual_ids"]
