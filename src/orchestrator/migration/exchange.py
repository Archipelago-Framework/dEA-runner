"""Transfer migrants and record the effect of each delivery on the population."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from algorithms.base import Algorithm, Individual
from archipelago_logging import wall_now

from ..config import MigrationConfig
from ..control.client import ControlClient
from .policies import choose_replacements, select_migrants


@dataclass
class Dispatch:
    indices: list[int]
    destinations: list[dict[str, Any]]
    individual_ids: list[str]
    genome_hashes: list[str]
    fitnesses: list[float]
    payload_bytes: int


def dispatch_migrants(
    algorithm: Algorithm, policy: MigrationConfig, control: ControlClient, population: list[Individual], generation: int
) -> Dispatch | None:
    """Return the selected positions and dispatch records so the island can account for each transfer."""
    ctx = algorithm.ctx
    indices = select_migrants(
        policy.selection,
        population,
        policy.num_migrants,
        ctx.rng,
        ctx.problem,
        **policy.selection_params,
    )
    if not indices:
        return None

    emigrants = [population[index] for index in indices]
    payloads = [algorithm.serialize_migrant(individual) for individual in emigrants]
    individual_ids = [individual.individual_id for individual in emigrants]
    fitnesses = [float(individual.fitness) for individual in emigrants]
    genome_hashes = [algorithm.genome_hash(individual) for individual in emigrants]

    source_wall = wall_now()
    dispatched = control.migrate(
        migrants=payloads,
        individual_ids=individual_ids,
        fitnesses=fitnesses,
        genome_hashes=genome_hashes,
        source_generation=generation,
        source_wall=source_wall,
    )

    payload_bytes = len(json.dumps(payloads).encode("utf-8"))
    return Dispatch(indices, dispatched, individual_ids, genome_hashes, fitnesses, payload_bytes)


def integrate_delivery(
    algorithm: Algorithm, policy: MigrationConfig, population: list[Individual], generation: int, delivery: dict[str, Any], clock_offset_ns: int
) -> int:
    """Re-evaluate arrivals locally and record the leader before this delivery."""
    ctx = algorithm.ctx
    incoming: list[Individual] = []
    for payload, origin_id in zip(delivery.get("migrants") or [], delivery.get("individual_ids") or []):
        individual = algorithm.deserialize_migrant(payload)
        individual.origin_island = int(delivery["source_island"])
        individual.origin_individual_id = origin_id
        incoming.append(individual)

    if not incoming:
        return 0

    pick_best = max if ctx.problem.maximising else min
    pre_migration_best = pick_best(population, key=lambda individual: individual.fitness, default=None)
    incoming = ctx.evaluate_all(incoming)

    victims = choose_replacements(
        policy.replacement,
        population,
        incoming,
        ctx.rng,
        ctx.problem,
        **policy.replacement_params,
    )
    replaced_ids = [population[index].individual_id for index in victims]
    for position, index in enumerate(victims):
        population[index] = incoming[position]
    for individual in incoming[len(victims) :]:
        population.append(individual)

    latency = None
    dispatched_at = delivery.get("dispatched_master_wall")
    if dispatched_at is not None:
        latency = (wall_now() + clock_offset_ns / 1e9) - float(dispatched_at)

    ctx.logger.migration_arrive(
        generation=generation,
        migration_id=delivery["migration_id"],
        source_island=int(delivery["source_island"]),
        dest_island=ctx.island_id,
        source_generation=int(delivery["source_generation"]),
        dest_generation=generation,
        pre_migration_best_individual_id=pre_migration_best.individual_id if pre_migration_best is not None else None,
        origin_individual_ids=list(delivery.get("individual_ids") or []),
        arrived_individual_ids=[individual.individual_id for individual in incoming],
        replaced_individual_ids=replaced_ids,
        migrant_fitnesses=[float(individual.fitness) for individual in incoming],
        replacement_policy=policy.replacement,
        latency_seconds=latency,
        generational_drift=generation - int(delivery["source_generation"]),
    )
    return len(incoming)
