from __future__ import annotations

from typing import Sequence

import numpy as np

SAMPLE_SIZE = 256


# The reported size is None when the whole population was used.
def sample_indices(count: int, rng: np.random.Generator) -> tuple[np.ndarray, int | None]:
    if count <= SAMPLE_SIZE:
        return np.arange(count), None
    return rng.choice(count, size=SAMPLE_SIZE, replace=False), SAMPLE_SIZE


def _mean_pairwise(distances: np.ndarray) -> float:
    count = distances.shape[0]
    if count < 2:
        return 0.0
    upper = np.triu_indices(count, k=1)
    return float(np.mean(distances[upper]))


def mean_pairwise_euclidean(
    genomes: Sequence[np.ndarray],
    rng: np.random.Generator,
    *,
    normaliser: float | None = None,
) -> tuple[float, str, int | None]:
    matrix = np.asarray(genomes, dtype=float)
    indices, reported = sample_indices(matrix.shape[0], rng)
    sampled = matrix[indices]
    differences = sampled[:, None, :] - sampled[None, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=-1))
    value = _mean_pairwise(distances)
    if normaliser and normaliser > 0:
        return value / normaliser, "mean_pairwise_euclidean_normalised", reported
    return value, "mean_pairwise_euclidean", reported


def _mean_mismatch(matrix: np.ndarray, rng: np.random.Generator, metric: str) -> tuple[float, str, int | None]:
    indices, reported = sample_indices(matrix.shape[0], rng)
    sampled = matrix[indices]
    differences = (sampled[:, None, :] != sampled[None, :, :]).sum(axis=-1).astype(float)
    return _mean_pairwise(differences) / max(1, matrix.shape[1]), metric, reported


def mean_pairwise_hamming(
    genomes: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> tuple[float, str, int | None]:
    return _mean_mismatch(np.asarray(genomes, dtype=np.int8), rng, "mean_pairwise_hamming_normalised")


def mean_pairwise_position_mismatch(
    genomes: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> tuple[float, str, int | None]:
    return _mean_mismatch(np.asarray(genomes, dtype=int), rng, "mean_pairwise_position_mismatch_normalised")


def unique_signature_ratio(signatures: Sequence[str]) -> tuple[float, str, int | None]:
    if not signatures:
        return 0.0, "unique_signature_ratio", None
    return len(set(signatures)) / len(signatures), "unique_signature_ratio", None
