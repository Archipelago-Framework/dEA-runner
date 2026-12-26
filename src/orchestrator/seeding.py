from __future__ import annotations

import os

import numpy as np


# SeedSequence guarantees independent streams, which seed + island_id would not.
# The first key separates the islands' streams (0) from the broker's (1).
def _derive(run_seed: int, *spawn_key: int) -> int:
    sequence = np.random.SeedSequence(run_seed, spawn_key=spawn_key)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def seed_for_island(run_seed: int | None, island_id: int) -> int:
    if run_seed is None:
        return int.from_bytes(os.urandom(8), "little")
    return _derive(run_seed, 0, island_id)


# One stream per source island makes its n-th migration pick the same destination in every run.
def seed_for_broker(run_seed: int | None, source_island: int) -> int | None:
    if run_seed is None:
        return None
    return _derive(run_seed, 1, source_island)
