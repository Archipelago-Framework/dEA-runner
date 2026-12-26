from __future__ import annotations

import numpy as np
import pytest

from algorithms.diversity import (
    SAMPLE_SIZE,
    mean_pairwise_euclidean,
    mean_pairwise_hamming,
    mean_pairwise_position_mismatch,
    sample_indices,
    unique_signature_ratio,
)


def test_a_converged_population_has_zero_diversity(rng):
    identical = [np.array([1.0, 2.0, 3.0]) for _ in range(20)]
    value, _metric, _sample = mean_pairwise_euclidean(identical, rng)
    assert value == pytest.approx(0.0)

    bits = [np.array([1, 0, 1, 1], dtype=np.int8) for _ in range(20)]
    assert mean_pairwise_hamming(bits, rng)[0] == pytest.approx(0.0)

    tours = [np.arange(8) for _ in range(20)]
    assert mean_pairwise_position_mismatch(tours, rng)[0] == pytest.approx(0.0)

    assert unique_signature_ratio(["add(x,1)"] * 20)[0] == pytest.approx(0.05)


def test_random_bitstrings_have_about_half_hamming_diversity(rng):
    population = [rng.integers(0, 2, 200, dtype=np.int8) for _ in range(60)]
    value, metric, _sample = mean_pairwise_hamming(population, rng)
    assert metric == "mean_pairwise_hamming_normalised"
    assert 0.45 < value < 0.55


def test_normalised_euclidean_is_comparable_across_problem_scales(rng):
    small = [rng.uniform(-5.12, 5.12, 10) for _ in range(50)]
    large = [rng.uniform(-600, 600, 10) for _ in range(50)]
    small_value, _m, _s = mean_pairwise_euclidean(small, rng, normaliser=float(np.linalg.norm(np.full(10, 10.24))))
    large_value, _m, _s = mean_pairwise_euclidean(large, rng, normaliser=float(np.linalg.norm(np.full(10, 1200.0))))
    assert abs(small_value - large_value) < 0.05


def test_sampling_reports_null_when_the_whole_population_was_used(rng):
    indices, reported = sample_indices(100, rng)
    assert reported is None and len(indices) == 100

    indices, reported = sample_indices(5000, rng)
    assert reported == len(indices) == SAMPLE_SIZE
    assert len(set(indices.tolist())) == SAMPLE_SIZE


def test_single_individual_populations_do_not_divide_by_zero(rng):
    assert mean_pairwise_euclidean([np.array([1.0])], rng)[0] == 0.0
    assert mean_pairwise_hamming([np.array([1], dtype=np.int8)], rng)[0] == 0.0
    assert unique_signature_ratio(["x"])[0] == 1.0
    assert unique_signature_ratio([])[0] == 0.0
