"""Differential evolution."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms.de import BOUND_HANDLERS, MUTATION_STRATEGIES, DifferentialEvolution, _apply_bounds


@pytest.mark.parametrize("strategy", MUTATION_STRATEGIES)
def test_every_de_strategy_runs_and_stays_in_bounds(strategy, make_context):
    ctx = make_context("sphere", {"dimension": 8})
    algorithm = DifferentialEvolution(ctx, strategy=strategy)
    population = algorithm.initialize(20)
    for generation in range(1, 6):
        ctx.generation = generation
        population = algorithm.step(population)
        for individual in population:
            assert np.all(individual.genome >= algorithm.lower - 1e-9)
            assert np.all(individual.genome <= algorithm.upper + 1e-9)
    assert len(population) == 20


def test_de_rejects_a_population_too_small_for_its_strategy(make_context):
    ctx = make_context("sphere", {"dimension": 5})
    with pytest.raises(ValueError, match="at least 6"):
        DifferentialEvolution(ctx, strategy="rand/2").initialize(5)


def test_de_binomial_crossover_always_takes_at_least_one_donor_component(make_context):
    """The forced j_rand index; without it a trial can equal its target exactly."""
    ctx = make_context("sphere", {"dimension": 20})
    algorithm = DifferentialEvolution(ctx, cr=0.0)
    target = np.zeros(20)
    donor = np.ones(20)
    for _ in range(200):
        trial = algorithm._binomial_crossover(target, donor)
        assert int(np.sum(trial == 1.0)) == 1


def test_de_difference_vector_indices_are_distinct_and_exclude_the_target(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    algorithm = DifferentialEvolution(ctx)
    for target in range(10):
        for _ in range(50):
            indices = algorithm._distinct_indices(10, exclude=target, count=3)
            assert len(set(indices.tolist())) == 3
            assert target not in indices.tolist()


def test_de_exponential_crossover_takes_a_contiguous_circular_block(make_context):
    ctx = make_context("sphere", {"dimension": 12})
    algorithm = DifferentialEvolution(ctx, crossover="exp", cr=0.7)
    target, donor = np.zeros(12), np.ones(12)
    for _ in range(200):
        trial = algorithm._exponential_crossover(target, donor)
        taken = trial == 1.0
        assert taken.sum() >= 1

        starts = [index for index in range(12) if taken[index] and not taken[(index - 1) % 12]]
        assert len(starts) <= 1
        if starts:
            rotated = np.roll(taken, -starts[0])
            assert np.array_equal(rotated, np.arange(12) < taken.sum())


@pytest.mark.parametrize("method", BOUND_HANDLERS)
def test_every_bound_handler_returns_a_point_inside_the_box(method, rng):
    lower, upper = np.full(6, -5.0), np.full(6, 5.0)
    target = np.zeros(6)
    for _ in range(200):
        trial = rng.uniform(-20, 20, size=6)
        repaired = _apply_bounds(trial, target, lower, upper, method, rng)
        assert np.all(repaired >= lower - 1e-9) and np.all(repaired <= upper + 1e-9)


def test_de_selection_is_greedy_and_never_worsens_the_population(make_context):
    ctx = make_context("sphere", {"dimension": 6})
    algorithm = DifferentialEvolution(ctx)
    population = algorithm.initialize(20)
    previous = sorted(individual.fitness for individual in population)
    for generation in range(1, 10):
        ctx.generation = generation
        population = algorithm.step(population)
        current = sorted(individual.fitness for individual in population)
        assert all(new <= old + 1e-12 for new, old in zip(current, previous))
        previous = current


def test_de_records_the_full_differential_provenance(make_context):
    """A trial has four parents; recording only the target erases DE's structure."""
    ctx = make_context("sphere", {"dimension": 5})
    algorithm = DifferentialEvolution(ctx, strategy="rand/1")
    population = algorithm.initialize(10)
    ctx.generation = 1
    updated = algorithm.step(population)
    trials = [ind for ind in updated if ind.operator == "de_trial"]
    assert trials and all(len(trial.parent_ids) == 4 for trial in trials)
