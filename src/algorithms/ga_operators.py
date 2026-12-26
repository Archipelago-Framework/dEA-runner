"""Selection, crossover and mutation for binary and permutation genomes."""

from __future__ import annotations

import numpy as np


def tournament_selection(
    fitnesses: np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
    maximising: bool,
    count: int,
) -> np.ndarray:
    """Tournament selection with replacement: sample ``k``, take the best."""
    population_size = fitnesses.size
    contenders = rng.integers(0, population_size, size=(count, tournament_size))
    contender_fitnesses = fitnesses[contenders]
    picker = np.argmax if maximising else np.argmin
    winners = picker(contender_fitnesses, axis=1)
    return contenders[np.arange(count), winners]


def linear_rank_selection(
    fitnesses: np.ndarray,
    pressure: float,
    rng: np.random.Generator,
    maximising: bool,
    count: int,
) -> np.ndarray:
    """Linear ranking selection."""
    population_size = fitnesses.size
    if population_size < 2:
        return np.zeros(count, dtype=int)
    order = np.argsort(fitnesses)
    if maximising:
        ranks = np.empty(population_size, dtype=float)
        ranks[order] = np.arange(population_size, dtype=float)
    else:
        ranks = np.empty(population_size, dtype=float)
        ranks[order] = np.arange(population_size - 1, -1, -1, dtype=float)

    probabilities = (2.0 - pressure) / population_size + (2.0 * ranks * (pressure - 1.0) / (population_size * (population_size - 1)))
    probabilities = np.clip(probabilities, 0.0, None)
    probabilities /= probabilities.sum()
    return rng.choice(population_size, size=count, replace=True, p=probabilities)


def one_point_crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Single-point crossover."""
    length = parent_a.size
    if length < 2:
        return parent_a.copy(), parent_b.copy()
    cut = int(rng.integers(1, length))
    return (
        np.concatenate([parent_a[:cut], parent_b[cut:]]),
        np.concatenate([parent_b[:cut], parent_a[cut:]]),
    )


def two_point_crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two-point crossover."""
    length = parent_a.size
    if length < 3:
        return one_point_crossover(parent_a, parent_b, rng)
    cut_a, cut_b = sorted(rng.choice(np.arange(1, length), size=2, replace=False))
    child_a, child_b = parent_a.copy(), parent_b.copy()
    child_a[cut_a:cut_b] = parent_b[cut_a:cut_b]
    child_b[cut_a:cut_b] = parent_a[cut_a:cut_b]
    return child_a, child_b


def uniform_crossover(
    parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator, swap_probability: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform crossover: each locus is independently swapped with probability p."""
    mask = rng.random(parent_a.size) < swap_probability
    child_a, child_b = parent_a.copy(), parent_b.copy()
    child_a[mask] = parent_b[mask]
    child_b[mask] = parent_a[mask]
    return child_a, child_b


def bit_flip_mutation(genome: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Independent per-bit flip."""
    mutant = genome.copy()
    flips = rng.random(genome.size) < rate
    mutant[flips] ^= 1
    return mutant


def order_crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Order crossover (OX)."""

    def build(primary: np.ndarray, secondary: np.ndarray, start: int, end: int) -> np.ndarray:
        """Fill one child: the donor slice, then the other parent's order."""
        length = primary.size
        child = np.full(length, -1, dtype=int)
        child[start:end] = primary[start:end]
        taken = set(primary[start:end].tolist())
        write = end % length
        for offset in range(length):
            allele = int(secondary[(end + offset) % length])
            if allele in taken:
                continue
            child[write] = allele
            write = (write + 1) % length
        return child

    length = parent_a.size
    if length < 3:
        return parent_a.copy(), parent_b.copy()
    start, end = sorted(rng.choice(np.arange(1, length), size=2, replace=False))
    return build(parent_a, parent_b, start, end), build(parent_b, parent_a, start, end)


def partially_mapped_crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Partially mapped crossover (PMX)."""

    def build(primary: np.ndarray, secondary: np.ndarray, start: int, end: int) -> np.ndarray:
        """Fill one child from the mapping induced by the swapped slice."""
        length = primary.size
        child = primary.copy()
        child[start:end] = secondary[start:end]
        mapping = {int(secondary[i]): int(primary[i]) for i in range(start, end)}
        for position in list(range(0, start)) + list(range(end, length)):
            allele = int(child[position])
            seen = 0
            while allele in mapping and seen <= length:
                allele = mapping[allele]
                seen += 1
            child[position] = allele
        return child

    length = parent_a.size
    if length < 3:
        return parent_a.copy(), parent_b.copy()
    start, end = sorted(rng.choice(np.arange(1, length), size=2, replace=False))
    return build(parent_a, parent_b, start, end), build(parent_b, parent_a, start, end)


def cycle_crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Cycle crossover (CX)."""
    length = parent_a.size
    position_of = {int(value): index for index, value in enumerate(parent_a)}
    child_a, child_b = parent_b.copy(), parent_a.copy()

    visited = np.zeros(length, dtype=bool)
    cycle_index = 0
    for start in range(length):
        if visited[start]:
            continue
        index = start
        cycle: list[int] = []
        while not visited[index]:
            visited[index] = True
            cycle.append(index)
            index = position_of[int(parent_b[index])]
        if cycle_index % 2 == 0:
            for position in cycle:
                child_a[position] = parent_a[position]
                child_b[position] = parent_b[position]
        cycle_index += 1
    return child_a, child_b


def swap_mutation(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exchange two randomly chosen positions. The minimal permutation move."""
    mutant = genome.copy()
    if mutant.size < 2:
        return mutant
    i, j = rng.choice(mutant.size, size=2, replace=False)
    mutant[i], mutant[j] = mutant[j], mutant[i]
    return mutant


def inversion_mutation(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reverse a random subsequence."""
    mutant = genome.copy()
    if mutant.size < 2:
        return mutant
    start, end = sorted(rng.choice(mutant.size, size=2, replace=False))
    mutant[start : end + 1] = mutant[start : end + 1][::-1]
    return mutant


def scramble_mutation(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly shuffle a subsequence. More disruptive than inversion."""
    mutant = genome.copy()
    if mutant.size < 2:
        return mutant
    start, end = sorted(rng.choice(mutant.size, size=2, replace=False))
    segment = mutant[start : end + 1]
    rng.shuffle(segment)
    mutant[start : end + 1] = segment
    return mutant


def insertion_mutation(genome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Remove one element and reinsert it elsewhere, shifting the rest."""
    mutant = genome.copy()
    if mutant.size < 2:
        return mutant
    source, target = rng.choice(mutant.size, size=2, replace=False)
    value = mutant[source]
    mutant = np.delete(mutant, source)
    return np.insert(mutant, target, value)
