"""Particle swarm optimization."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms.pso import ParticleSwarmOptimization
from archipelago_logging import GenomeEncoding, genome_hash


def test_pso_velocity_is_clamped(make_context):
    ctx = make_context("sphere", {"dimension": 10})
    algorithm = ParticleSwarmOptimization(ctx, velocity_clamp=0.1)
    population = algorithm.initialize(20)
    for generation in range(1, 15):
        ctx.generation = generation
        population = algorithm.step(population)
        for particle in population:
            assert np.all(np.abs(particle.velocity) <= algorithm.v_max + 1e-9)


def test_pso_positions_stay_in_bounds(make_context):
    ctx = make_context("rastrigin", {"dimension": 8})
    algorithm = ParticleSwarmOptimization(ctx)
    population = algorithm.initialize(20)
    for generation in range(1, 20):
        ctx.generation = generation
        population = algorithm.step(population)
        for particle in population:
            assert np.all(particle.genome >= algorithm.lower - 1e-9)
            assert np.all(particle.genome <= algorithm.upper + 1e-9)


def test_pso_personal_best_is_monotone(make_context):
    ctx = make_context("sphere", {"dimension": 5})
    algorithm = ParticleSwarmOptimization(ctx)
    population = algorithm.initialize(15)
    bests = [particle.best_fitness for particle in population]
    for generation in range(1, 10):
        ctx.generation = generation
        population = algorithm.step(population)
        current = [particle.best_fitness for particle in population]
        assert all(new <= old + 1e-12 for new, old in zip(current, bests))
        bests = current


def test_pso_random_coefficients_are_drawn_per_component(make_context):
    """Per-particle draws would turn the stochastic search into a scaled line search."""
    ctx = make_context("sphere", {"dimension": 30})
    algorithm = ParticleSwarmOptimization(ctx, inertia=0.0, constriction=False)
    population = algorithm.initialize(10)
    ctx.generation = 1
    moved = algorithm.step(population)
    particle = moved[0]
    displacement = particle.velocity
    assert np.std(displacement) > 0


def test_pso_ring_topology_uses_local_informants(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    algorithm = ParticleSwarmOptimization(ctx, topology="ring", neighbourhood_size=1)
    population = algorithm.initialize(12)
    algorithm._population = population
    informants = algorithm._informant_indices(12)
    for index, informant in enumerate(informants):
        assert informant in ((index - 1) % 12, index, (index + 1) % 12)


def test_pso_gbest_topology_gives_every_particle_the_same_informant(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    algorithm = ParticleSwarmOptimization(ctx, topology="gbest")
    population = algorithm.initialize(12)
    algorithm._population = population
    assert len(set(algorithm._informant_indices(12).tolist())) == 1


def test_pso_constriction_requires_phi_above_four(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    with pytest.raises(ValueError, match="cognitive \\+ social > 4"):
        ParticleSwarmOptimization(ctx, constriction=True, cognitive=1.0, social=1.0)


def test_pso_constriction_coefficient_matches_clerc_and_kennedy(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    algorithm = ParticleSwarmOptimization(ctx, constriction=True, cognitive=2.05, social=2.05)
    assert algorithm.chi == pytest.approx(0.72984, abs=1e-4)


def test_pso_inertia_decreases_linearly_over_the_run(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    algorithm = ParticleSwarmOptimization(ctx, inertia=0.9, inertia_final=0.4, total_generations=11, constriction=False)
    assert algorithm._inertia() == pytest.approx(0.9)
    algorithm._generation = 5
    assert algorithm._inertia() == pytest.approx(0.65)
    algorithm._generation = 10
    assert algorithm._inertia() == pytest.approx(0.4)


def test_pso_migrant_carries_velocity_and_personal_best(make_context):
    """A migrant stripped of momentum would make migration look far more disruptive."""
    ctx = make_context("sphere", {"dimension": 6})
    algorithm = ParticleSwarmOptimization(ctx)
    population = algorithm.initialize(10)
    payload = algorithm.serialize_migrant(population[0])
    assert payload["velocity"] is not None and payload["best_genome"] is not None
    restored = algorithm.deserialize_migrant(payload)
    assert np.allclose(restored.velocity, population[0].velocity)
    assert np.allclose(restored.best_genome, population[0].best_genome)


def test_pso_logged_genome_hash_ignores_velocity(make_context):
    ctx = make_context("sphere", {"dimension": 4})
    algorithm = ParticleSwarmOptimization(ctx)
    population = algorithm.initialize(4)
    particle = population[0]
    before = genome_hash(GenomeEncoding.REAL_VECTOR_VELOCITY, algorithm.genome_for_log(particle))
    particle.velocity = particle.velocity * -3.0
    after = genome_hash(GenomeEncoding.REAL_VECTOR_VELOCITY, algorithm.genome_for_log(particle))
    assert before == after
