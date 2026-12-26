"""Evaluation, generation and migration records."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, FiniteFloat, NonNegativeInt, field_validator

from .base import IslandEvent


class EvaluationEvent(IslandEvent):
    """One individual was evaluated. The atomic unit of the whole format."""

    type: Literal["evaluation"] = "evaluation"
    individual_id: str = Field(description="Globally unique within the run. See archipelago_logging.ids.")
    parent_ids: list[str] = Field(
        default_factory=list,
        description="Always a list: empty for init, one element for mutation, two or more for recombination. A uniform type means downstream never branches on the operator just to read the parents.",
    )
    operator: str = Field(description="What produced this individual; see Operator.")
    fitness: float = Field(
        description="The value the search optimises. For a constrained problem this is the PENALISED objective; see `objective` for the raw one. Orientation is given by generation_end.maximising.",
    )
    objective: float | None = Field(
        default=None,
        description="The raw, unpenalised objective value. Equal to `fitness` for an unconstrained problem, and omitted there.",
    )
    feasible: bool | None = Field(
        default=None,
        description="Constraint satisfaction, where the problem defines constraints (e.g. the knapsack capacity). None where the problem is unconstrained.",
    )
    constraint_violation: float | None = Field(default=None, description="Total violation magnitude; 0.0 when feasible.")
    eval_index: int = Field(
        description="Per-island monotonic evaluation counter, gap-free. This is the index of the point in the island's search trajectory.",
    )
    genome_encoding: str
    genome_hash: str = Field(description="128-bit blake2b of the location signature. Always present.")
    genome_repr: Any = Field(description="Genome body, present on every row; interpretation depends on genome_repr_mode.")
    genome_repr_mode: str = Field(description="'compact' | 'full'. See archipelago_logging.genome.")
    gp_exact_constants: list[tuple[NonNegativeInt, FiniteFloat]] | None = Field(
        default=None,
        description="GP only. Exact values for constants rounded in genome_repr, indexed by zero-based constant occurrence in the prefix tree.",
    )

    @field_validator("genome_repr")
    @classmethod
    def _genome_body_present(cls, value: Any) -> Any:
        """Reject a row without a genome body: the clustering module positions rows by it."""
        if value is None or value == "" or (isinstance(value, (list, dict)) and not value):
            raise ValueError("every evaluation row must carry a genome body")
        return value

    genome_precision_decimals: int | None = Field(
        default=None,
        description="Rounding used to form the signature for real encodings. Hashes from runs with different precision are NOT comparable.",
    )
    genome_dim: int | None = None
    origin_island: int | None = Field(
        default=None,
        description="For an individual that arrived by migration, the island it was born on. Denormalised on purpose: it lets a streaming consumer recognise a migrant without having buffered the migration_arrive record.",
    )
    origin_individual_id: str | None = Field(default=None, description="This individual's id on its island of birth.")
    is_island_best: bool | None = Field(default=None, description="True when this evaluation improved the island's best-so-far.")


class GenerationEndEvent(IslandEvent):
    """Per-generation summary so downstream need not replay every evaluation."""

    type: Literal["generation_end"] = "generation_end"
    best_fitness: float
    mean_fitness: float
    worst_fitness: float
    median_fitness: float
    std_fitness: float
    maximising: bool = Field(description="Orientation of `fitness`. Recorded.")
    best_individual_id: str | None = None
    best_genome_hash: str | None = None
    best_so_far_fitness: float | None = Field(default=None, description="Island best across all generations to date, not just this one.")
    generations_since_improvement: int | None = Field(
        default=None,
        description="Generations since best_so_far_fitness last improved.",
    )
    diversity: float | None = Field(default=None, description="Population diversity; see diversity_metric for its definition.")
    diversity_metric: str | None = Field(
        default=None,
        description="Name of the diversity measure, e.g. 'mean_pairwise_euclidean', 'mean_pairwise_hamming', 'fitness_std'. Representation-dependent, so the name must be logged with the value.",
    )
    diversity_sample_size: int | None = Field(
        default=None,
        description="Number of individuals sampled for the O(n^2) pairwise measures. Null means the whole population was used.",
    )
    unique_genome_hashes: int | None = Field(
        default=None, description="Distinct location signatures in the population; a cheap premature-convergence indicator."
    )
    population_size: int
    evaluations_this_generation: int
    evaluations_total: int
    wallclock_seconds: float = Field(description="Wall-clock duration of this generation on this island.")
    migrants_received_this_generation: int = 0
    migrants_sent_this_generation: int = 0


class MigrationSendEvent(IslandEvent):
    """Migrants left the source island. Emitted by the source island."""

    type: Literal["migration_send"] = "migration_send"
    migration_id: str = Field(description="Join key linking this to its migration_arrive.")
    source_island: int
    dest_island: int
    source_generation: int
    migrant_individual_ids: list[str]
    migrant_genome_hashes: list[str]
    migrant_fitnesses: list[float]
    num_migrants: int
    topology: str
    selection_policy: str = Field(description="How migrants were chosen, e.g. 'best', 'random', 'tournament'.")
    migration_interval: int = Field(description="Generations between migration attempts on this island.")
    payload_bytes: int | None = Field(
        default=None,
        description="Serialised size of the transferred payload. Makes the cost of a migration policy measurable -- sending 5 tree genomes is not the same transfer as sending 5 bitstrings.",
    )


class MigrationArriveEvent(IslandEvent):
    """Migrants were integrated into the destination island's population."""

    type: Literal["migration_arrive"] = "migration_arrive"
    migration_id: str
    source_island: int
    dest_island: int
    source_generation: int
    dest_generation: int
    pre_migration_best_individual_id: str | None = Field(default=None, description="Receiver's population leader immediately before this delivery.")
    origin_individual_ids: list[str] = Field(description="Ids the migrants carried on the source island.")
    arrived_individual_ids: list[str] = Field(
        description="New ids minted on arrival. A migrant is a distinct individual at its destination -- it has its own evaluation record there -- so it gets its own id, and origin_individual_ids carries the cross-island...",
    )
    replaced_individual_ids: list[str] = Field(
        default_factory=list,
        description="Individuals evicted from the destination population to make room. Empty if the replacement policy grew the population instead.",
    )
    migrant_fitnesses: list[float] = Field(default_factory=list)
    replacement_policy: str
    latency_seconds: float | None = Field(
        default=None,
        description="Wall-clock in-flight time, corrected with the two islands' clock offsets. Null if either offset is unknown.",
    )
    generational_drift: int | None = Field(default=None, description="dest_generation - source_generation.")
