"""Evolution strategies."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms.es import SIGMA_FLOOR, EvolutionStrategy
from archipelago_logging import GenomeEncoding, genome_hash


def test_es_learning_rates_match_the_standard_settings(make_context):
    ctx = make_context("sphere", {"dimension": 16})
    algorithm = EvolutionStrategy(ctx)
    assert algorithm.tau == pytest.approx(1.0 / np.sqrt(2.0 * np.sqrt(16)))
    assert algorithm.tau_prime == pytest.approx(1.0 / np.sqrt(2.0 * 16))


def test_es_mutation_changes_the_step_sizes(make_context):
    ctx = make_context("sphere", {"dimension": 10})
    algorithm = EvolutionStrategy(ctx)
    sigma = np.full(10, 0.5)
    _genome, new_sigma = algorithm._mutate(np.zeros(10), sigma)
    assert not np.allclose(new_sigma, sigma)
    assert np.all(new_sigma > 0)


def test_es_step_sizes_never_reach_zero(make_context):
    """A zero step size freezes a lineage permanently."""
    ctx = make_context("sphere", {"dimension": 6})
    algorithm = EvolutionStrategy(ctx)
    sigma = np.full(6, 1e-300)
    for _ in range(200):
        _genome, sigma = algorithm._mutate(np.zeros(6), sigma)
        assert np.all(sigma >= SIGMA_FLOOR)


def test_es_mutation_uses_the_new_sigma_for_the_object_variables(make_context):
    """Order matters: selection must judge a step size by the offspring it produced."""
    ctx = make_context("sphere", {"dimension": 20, "lower": -1e6, "upper": 1e6})
    algorithm = EvolutionStrategy(ctx)
    genome, sigma = algorithm._mutate(np.zeros(20), np.full(20, 1000.0))
    scale = float(np.mean(np.abs(genome)))
    assert scale > 100.0
    assert np.mean(sigma) > 100.0


@pytest.mark.parametrize("selection", ["comma", "plus"])
@pytest.mark.parametrize("sigma_mode", ["n_sigma", "single"])
def test_es_selection_variants_preserve_mu_and_improve(selection, sigma_mode, make_context):
    ctx = make_context("sphere", {"dimension": 8})
    algorithm = EvolutionStrategy(ctx, selection=selection, sigma_mode=sigma_mode, offspring_per_parent=5)
    population = algorithm.initialize(8)
    initial = ctx.best_fitness
    for generation in range(1, 25):
        ctx.generation = generation
        population = algorithm.step(population)
        assert len(population) == 8
    assert ctx.best_fitness < initial


def test_es_plus_selection_never_loses_the_best(make_context):
    ctx = make_context("sphere", {"dimension": 6})
    algorithm = EvolutionStrategy(ctx, selection="plus", offspring_per_parent=3)
    population = algorithm.initialize(6)
    best = min(individual.fitness for individual in population)
    for generation in range(1, 10):
        ctx.generation = generation
        population = algorithm.step(population)
        current = min(individual.fitness for individual in population)
        assert current <= best + 1e-12
        best = current


def test_es_produces_lambda_offspring_per_generation(make_context):
    ctx = make_context("sphere", {"dimension": 5})
    algorithm = EvolutionStrategy(ctx, offspring_per_parent=7)
    population = algorithm.initialize(10)
    before = ctx.evaluations
    ctx.generation = 1
    algorithm.step(population)
    assert ctx.evaluations - before == 70


@pytest.mark.parametrize("recombination", ["discrete", "intermediate", "none"])
def test_es_recombination_variants(recombination, make_context):
    ctx = make_context("sphere", {"dimension": 6})
    algorithm = EvolutionStrategy(ctx, recombination=recombination, rho=3)
    population = algorithm.initialize(6)
    ctx.generation = 1
    assert len(algorithm.step(population)) == 6


def test_es_migrant_carries_its_step_sizes(make_context):
    """Resetting sigma on arrival would confound any measurement of migration's effect."""
    ctx = make_context("sphere", {"dimension": 7})
    algorithm = EvolutionStrategy(ctx)
    population = algorithm.initialize(6)
    payload = algorithm.serialize_migrant(population[0])
    assert payload["sigma"] is not None
    restored = algorithm.deserialize_migrant(payload)
    assert np.allclose(np.asarray(restored.sigma), np.asarray(population[0].sigma))


def test_es_logged_genome_hash_ignores_sigma(make_context):
    ctx = make_context("sphere", {"dimension": 5})
    algorithm = EvolutionStrategy(ctx)
    population = algorithm.initialize(4)
    individual = population[0]
    before = genome_hash(GenomeEncoding.REAL_VECTOR_SIGMA, algorithm.genome_for_log(individual))
    individual.sigma = np.asarray(individual.sigma) * 1000.0
    after = genome_hash(GenomeEncoding.REAL_VECTOR_SIGMA, algorithm.genome_for_log(individual))
    assert before == after
