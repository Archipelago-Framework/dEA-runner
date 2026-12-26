from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from archipelago_logging import EvaluationEvent, EventType, Operator
from archipelago_logging.events import EVENT_MODELS, IslandEvent

from ..log_reader import CallbackSink, new_run_id, parse_event


def _minimal_envelope(**extra):
    return {
        "run_id": "run-test",
        "emitter": "island:0",
        "seq": 0,
        "t_wall": 1.0,
        "t_mono_ns": 2,
        **extra,
    }


def test_every_event_type_is_registered():
    assert set(EVENT_MODELS) == {member.value for member in EventType}


def test_parse_event_round_trips_every_type():
    for type_name, model in EVENT_MODELS.items():
        required = {
            "run_start": dict(
                started_at="now",
                harness_version="0.2.0",
                algorithm="de",
                benchmark="sphere",
                num_islands=5,
                population_size=10,
                evaluation_budget=1000,
                evaluation_budget_per_island=200,
                target_generations=20,
                max_generations=500,
                backend="docker",
                migration={},
                datasets={"benchmark": "sphere"},
                config={},
            ),
            "island_start": dict(
                algorithm="de",
                algorithm_params={},
                benchmark="sphere",
                genome_encoding="real_vector",
                benchmark_params={"name": "sphere"},
                population_size=10,
                island_seed=1,
                hostname="h",
                pid=1,
            ),
            "evaluation": dict(
                individual_id="i00-g000000-n000000000",
                operator="init",
                fitness=1.0,
                eval_index=0,
                genome_encoding="real_vector",
                genome_hash="ab" * 16,
                genome_repr="AAAAAAAA8D8=",
                genome_repr_mode="compact",
            ),
            "generation_end": dict(
                best_fitness=1.0,
                mean_fitness=1.0,
                worst_fitness=1.0,
                median_fitness=1.0,
                std_fitness=0.0,
                maximising=False,
                population_size=10,
                evaluations_this_generation=10,
                evaluations_total=10,
                wallclock_seconds=0.1,
            ),
            "migration_send": dict(
                migration_id="mig-00-01-000000",
                source_island=0,
                dest_island=1,
                source_generation=1,
                migrant_individual_ids=[],
                migrant_genome_hashes=[],
                migrant_fitnesses=[],
                num_migrants=0,
                topology="ring",
                selection_policy="best",
                migration_interval=5,
            ),
            "migration_arrive": dict(
                migration_id="mig-00-01-000000",
                source_island=0,
                dest_island=1,
                source_generation=1,
                dest_generation=2,
                origin_individual_ids=[],
                arrived_individual_ids=[],
                replacement_policy="worst",
            ),
            "island_end": dict(
                termination_reason="completed",
                generations_completed=1,
                evaluations_total=1,
                wallclock_seconds=1.0,
            ),
            "run_end": dict(
                ended_at="now",
                termination_reason="completed",
                wallclock_seconds=1.0,
                islands_completed=1,
                islands_failed=0,
                total_evaluations=1,
                total_migration_events=0,
                total_migrants=0,
            ),
            "diagnostic": dict(message="hello"),
        }[type_name]

        island = {"island_id": 0, "generation": 0} if issubclass(model, IslandEvent) else {}
        event = model(**_minimal_envelope(**island, **required))
        record = json.loads(event.to_json_line())
        assert {"type", "run_id", "emitter", "seq", "t_wall", "t_mono_ns"} <= record.keys(), type_name
        assert record["type"] == type_name
        assert parse_event(record) == event


def test_an_undeclared_field_is_rejected():
    with pytest.raises(ValidationError, match="best_fitnes"):
        parse_event(
            _minimal_envelope(
                type="generation_end",
                best_fitness=1.0,
                mean_fitness=1.0,
                worst_fitness=1.0,
                median_fitness=1.0,
                std_fitness=0.0,
                maximising=False,
                population_size=1,
                evaluations_this_generation=1,
                evaluations_total=1,
                wallclock_seconds=0.0,
                best_fitnes=1.0,
            )
        )


def _evaluation(**overrides) -> EvaluationEvent:
    fields = dict(
        individual_id="i02-g000004-n000000123",
        parent_ids=["i02-g000003-n000000001", "i02-g000003-n000000002"],
        operator=Operator.CROSSOVER.value,
        fitness=1.25,
        eval_index=123,
        genome_encoding="real_vector",
        genome_hash="ab" * 16,
        genome_repr=[0.5, 1.5],
        genome_repr_mode="full",
    )
    fields.update(overrides)
    return EvaluationEvent(**_minimal_envelope(island_id=2, generation=4, **fields))


def test_optional_evaluation_fields_are_omitted_instead_of_null():
    record = json.loads(_evaluation().to_json_line())
    assert "feasible" not in record
    assert None not in record.values()


def test_an_evaluation_row_must_carry_everything_the_contract_lists():
    complete = _minimal_envelope(
        island_id=0,
        generation=0,
        individual_id="i00-g000000-n000000000",
        operator=Operator.INIT.value,
        fitness=1.0,
        eval_index=0,
        genome_encoding="real_vector",
        genome_hash="ab" * 16,
        genome_repr="AAAAAAAA8D8=",
        genome_repr_mode="compact",
    )
    EvaluationEvent(**complete)
    for field in ("island_id", "generation", "genome_repr", "genome_repr_mode"):
        with pytest.raises(ValidationError, match=field):
            EvaluationEvent(**{key: value for key, value in complete.items() if key != field})
    for empty in (None, "", []):
        with pytest.raises(ValidationError, match="must carry a genome body"):
            EvaluationEvent(**{**complete, "genome_repr": empty})


def test_island_records_say_which_island_and_generation_and_master_records_need_not():
    for type_name, model in EVENT_MODELS.items():
        fields = model.model_fields
        written_by_an_island = issubclass(model, IslandEvent)
        assert fields["island_id"].is_required() is written_by_an_island, type_name
        assert fields["generation"].is_required() is written_by_an_island, type_name
    assert not issubclass(EVENT_MODELS["diagnostic"], IslandEvent), "the master writes these too"


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_generation_and_island_hashes_match_evaluations_at_configured_precision(mode, monkeypatch, captured_lines):
    import numpy as np

    from algorithms.base import Individual
    from orchestrator import island
    from orchestrator.config import RunConfig
    from orchestrator.settings import ServiceSettings

    monkeypatch.setattr(island, "RedisStreamWriter", lambda *_args, **_kwargs: CallbackSink(captured_lines.append))
    config = RunConfig(
        run_id=new_run_id(),
        benchmark="sphere",
        benchmark_params={"dimension": 2},
        logging={"genome_mode": mode, "genome_precision_decimals": 2},
    )
    runner = island.IslandRunner(config, ServiceSettings(), 0, config.run_id)
    population = runner.ctx.evaluate_all(Individual(np.array([x, 0.0])) for x in (2.0, 1.001, 1.002))
    runner._emit_generation_end(population, 0, 0.0, 0, 0)

    first, best, nearby, summary = map(json.loads, captured_lines)
    assert first["genome_hash"] != best["genome_hash"] == nearby["genome_hash"]
    assert summary["unique_genome_hashes"] == 2
    assert summary["best_individual_id"] == best["individual_id"]
    assert summary["best_genome_hash"] == best["genome_hash"]
    assert runner._result("completed", None, 0.0).best_genome_hash == best["genome_hash"]
