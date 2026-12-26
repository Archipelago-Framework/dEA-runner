"""Genetic Algorithm with config-selectable binary or permutation encoding."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from archipelago_logging import GenomeEncoding, Operator
from benchmarks.base import Domain

from .base import Algorithm, Individual, IslandContext
from .diversity import mean_pairwise_hamming, mean_pairwise_position_mismatch
from .ga_operators import (
    bit_flip_mutation,
    cycle_crossover,
    insertion_mutation,
    inversion_mutation,
    linear_rank_selection,
    one_point_crossover,
    order_crossover,
    partially_mapped_crossover,
    scramble_mutation,
    swap_mutation,
    tournament_selection,
    two_point_crossover,
    uniform_crossover,
)

__all__ = [
    "GeneticAlgorithm",
    "tournament_selection",
    "linear_rank_selection",
    "one_point_crossover",
    "two_point_crossover",
    "uniform_crossover",
    "bit_flip_mutation",
    "order_crossover",
    "partially_mapped_crossover",
    "cycle_crossover",
    "swap_mutation",
    "inversion_mutation",
    "scramble_mutation",
    "insertion_mutation",
]


_BINARY_CROSSOVERS = {
    "one_point": one_point_crossover,
    "two_point": two_point_crossover,
    "uniform": uniform_crossover,
}
_PERMUTATION_CROSSOVERS = {
    "order": order_crossover,
    "ox": order_crossover,
    "pmx": partially_mapped_crossover,
    "cycle": cycle_crossover,
    "cx": cycle_crossover,
}
_PERMUTATION_MUTATIONS = {
    "swap": swap_mutation,
    "inversion": inversion_mutation,
    "scramble": scramble_mutation,
    "insertion": insertion_mutation,
}


class GeneticAlgorithm(Algorithm):
    """Generational GA with elitism, over bitstrings or permutations."""

    name = "ga"
    supported_domains = frozenset({Domain.BINARY, Domain.PERMUTATION})
    genome_encoding = GenomeEncoding.BITSTRING

    def __init__(
        self,
        ctx: IslandContext,
        representation: str = "auto",
        selection: str = "tournament",
        tournament_size: int = 3,
        rank_pressure: float = 1.7,
        crossover: str | None = None,
        crossover_rate: float = 0.9,
        mutation: str = "inversion",
        mutation_rate: float | None = None,
        elitism: int = 1,
        log_elites: bool = False,
    ) -> None:
        problem = ctx.problem
        if representation == "auto":
            representation = "binary" if problem.domain is Domain.BINARY else "permutation"
        if representation not in ("binary", "permutation"):
            raise ValueError(f"unknown representation {representation!r}")
        if representation == "binary" and problem.domain is not Domain.BINARY:
            raise ValueError("binary representation requires a binary-domain problem")
        if representation == "permutation" and problem.domain is not Domain.PERMUTATION:
            raise ValueError("permutation representation requires a permutation-domain problem")

        self.representation = representation
        self.genome_encoding = GenomeEncoding.BITSTRING if representation == "binary" else GenomeEncoding.PERMUTATION

        table = _BINARY_CROSSOVERS if representation == "binary" else _PERMUTATION_CROSSOVERS
        crossover_name = crossover or ("uniform" if representation == "binary" else "order")
        if crossover_name not in table:
            raise ValueError(f"unknown {representation} crossover {crossover_name!r}; available: {sorted(table)}")
        self._crossover = table[crossover_name]

        if representation == "permutation":
            if mutation not in _PERMUTATION_MUTATIONS:
                raise ValueError(f"unknown permutation mutation {mutation!r}; available: {sorted(_PERMUTATION_MUTATIONS)}")
            self._mutation = _PERMUTATION_MUTATIONS[mutation]
        self._mutation_name = mutation if representation == "permutation" else "bit_flip"

        if selection not in ("tournament", "rank"):
            raise ValueError(f"unknown selection {selection!r}; expected 'tournament' or 'rank'")
        self.selection = selection
        self.tournament_size = max(2, int(tournament_size))
        self.rank_pressure = float(rank_pressure)
        self.crossover_rate = float(crossover_rate)
        self.elitism = max(0, int(elitism))
        self.log_elites = bool(log_elites)

        length = getattr(problem, "dimension", 1)
        if mutation_rate is None:
            mutation_rate = 1.0 / max(1, length) if representation == "binary" else 0.2
        self.mutation_rate = float(mutation_rate)

        super().__init__(ctx)
        self.params = {
            "representation": representation,
            "selection": selection,
            "tournament_size": self.tournament_size,
            "rank_pressure": self.rank_pressure,
            "crossover": crossover_name,
            "crossover_rate": self.crossover_rate,
            "mutation": self._mutation_name,
            "mutation_rate": self.mutation_rate,
            "elitism": self.elitism,
            "log_elites": self.log_elites,
        }

    def initialize(self, population_size: int) -> list[Individual]:
        """Uniform random initialisation over the whole search space."""
        return self.ctx.evaluate_all(
            Individual(genome=self.problem.random_solution(self.rng), operator=Operator.INIT.value) for _ in range(population_size)
        )

    def _select_parents(self, population: Sequence[Individual], count: int) -> np.ndarray:
        fitnesses = np.fromiter((ind.fitness for ind in population), dtype=float, count=len(population))
        if self.selection == "tournament":
            return tournament_selection(fitnesses, self.tournament_size, self.rng, self.problem.maximising, count)
        return linear_rank_selection(fitnesses, self.rank_pressure, self.rng, self.problem.maximising, count)

    def _vary(self, parent_a: Individual, parent_b: Individual) -> list[Individual]:
        """Produce two offspring, labelling each with the operators that made it."""
        do_crossover = self.rng.random() < self.crossover_rate
        if do_crossover:
            genome_a, genome_b = self._crossover(parent_a.genome, parent_b.genome, self.rng)
            parent_ids = [parent_a.individual_id, parent_b.individual_id]
        else:
            genome_a, genome_b = parent_a.genome.copy(), parent_b.genome.copy()
            parent_ids = None

        offspring: list[Individual] = []
        for index, genome in enumerate((genome_a, genome_b)):
            sole_parent = parent_a if index == 0 else parent_b
            if self.representation == "binary":
                mutated_genome = bit_flip_mutation(genome, self.mutation_rate, self.rng)
                did_mutate = not np.array_equal(mutated_genome, genome)
                genome = mutated_genome
            else:
                did_mutate = self.rng.random() < self.mutation_rate
                if did_mutate:
                    genome = self._mutation(genome, self.rng)

            if do_crossover and did_mutate:
                operator = Operator.CROSSOVER_MUTATION.value
            elif do_crossover:
                operator = Operator.CROSSOVER.value
            elif did_mutate:
                operator = Operator.MUTATION.value
            else:
                operator = Operator.CLONE.value

            offspring.append(
                Individual(
                    genome=genome,
                    parent_ids=list(parent_ids) if parent_ids else [sole_parent.individual_id],
                    operator=operator,
                )
            )
        return offspring

    def step(self, population: list[Individual]) -> list[Individual]:
        """One generational cycle: elitism, selection, variation, replacement."""
        population_size = len(population)
        fitnesses = np.fromiter((ind.fitness for ind in population), dtype=float, count=population_size)
        order = np.argsort(-fitnesses if self.problem.maximising else fitnesses)

        elites = [population[index] for index in order[: self.elitism]]
        if self.log_elites:
            elites = self.ctx.evaluate_all(
                Individual(
                    genome=elite.genome.copy(),
                    parent_ids=[elite.individual_id],
                    operator=Operator.ELITE_COPY.value,
                )
                for elite in elites
            )

        needed = population_size - len(elites)
        parent_indices = self._select_parents(population, count=needed + (needed % 2))

        offspring: list[Individual] = []
        for pair in range(0, len(parent_indices), 2):
            children = self._vary(population[parent_indices[pair]], population[parent_indices[pair + 1]])
            offspring.extend(children)

        offspring = self.ctx.evaluate_all(offspring[:needed])
        return elites + offspring

    def diversity(self, population: Sequence[Individual]) -> tuple[float | None, str | None, int | None]:
        """Hamming distance for bitstrings, position mismatch for permutations."""
        genomes = [ind.genome for ind in population]
        if self.representation == "binary":
            return mean_pairwise_hamming(genomes, self.rng)
        return mean_pairwise_position_mismatch(genomes, self.rng)

    def serialize_migrant(self, individual: Individual) -> dict[str, Any]:
        """Pack an individual into a JSON-safe payload for transfer."""
        return {
            "genome": [int(value) for value in individual.genome],
            "fitness": float(individual.fitness),
            "individual_id": individual.individual_id,
        }

    def deserialize_migrant(self, payload: dict[str, Any]) -> Individual:
        """Rebuild an individual from a transferred payload."""
        dtype = np.int8 if self.representation == "binary" else int
        return Individual(
            genome=np.asarray(payload["genome"], dtype=dtype),
            operator=Operator.MIGRATION_ARRIVAL.value,
            parent_ids=[payload["individual_id"]],
            origin_individual_id=payload["individual_id"],
        )
