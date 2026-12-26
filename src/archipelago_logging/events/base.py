"""Shared fields and enumerations for runner events."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class EventType(str, Enum):
    """The ``type`` discriminator. Adding a member is a MINOR schema change."""

    RUN_START = "run_start"
    ISLAND_START = "island_start"
    EVALUATION = "evaluation"
    GENERATION_END = "generation_end"
    MIGRATION_SEND = "migration_send"
    MIGRATION_ARRIVE = "migration_arrive"
    ISLAND_END = "island_end"
    RUN_END = "run_end"
    DIAGNOSTIC = "diagnostic"


class RecordKind(str, Enum):
    """The ``kind`` field of a stream entry, so a consumer can route without decoding ``data``."""

    ROW = "row"
    EVENT = "event"

    @classmethod
    def of(cls, event_type: str) -> "RecordKind":
        """``row`` for an evaluation record, ``event`` for every other type."""
        return cls.ROW if event_type == EventType.EVALUATION.value else cls.EVENT


class Operator(str, Enum):
    """What produced an individual -- the label on the incoming STN edge."""

    INIT = "init"
    MUTATION = "mutation"
    CROSSOVER = "crossover"
    CROSSOVER_MUTATION = "crossover_mutation"
    DE_TRIAL = "de_trial"
    PSO_MOVE = "pso_move"
    ES_MUTATION = "es_mutation"
    MIGRATION_ARRIVAL = "migration_arrival"
    ELITE_COPY = "elite_copy"
    CLONE = "clone"


class TerminationReason(str, Enum):
    """Why a run or an island stopped. Field is typed ``str``."""

    COMPLETED = "completed"
    MAX_GENERATIONS = "max_generations"
    MAX_EVALUATIONS = "max_evaluations"
    TARGET_FITNESS_REACHED = "target_fitness_reached"
    STAGNATION = "stagnation"
    TIME_LIMIT = "time_limit"
    ERROR = "error"
    ABORTED = "aborted"


class DiagnosticLevel(str, Enum):
    """Severity of a diagnostic record."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class BaseEvent(BaseModel):
    """Fields present on every record in the stream."""

    # JSON has no inf or NaN: Pydantic would write them as null, leaving a record no reader
    # accepts. Rejecting them here fails the write that produced one, loudly.
    model_config = ConfigDict(extra="forbid", use_enum_values=True, validate_assignment=False, allow_inf_nan=False)

    type: str = Field(description="Event discriminator; one of EventType.")
    run_id: str = Field(description="Identifies the run. Every record in a run shares this value.")
    emitter: str = Field(
        description="Who wrote the record: 'master', or 'island:<id>'. Distinguishes a master-observed fact (run_start, run_end) from an island-observed one, and scopes `seq`, which counts per emitter.",
    )
    seq: int = Field(
        description="Per-emitter monotonic counter starting at 0. The authoritative ordering of one emitter's records; unaffected by clock skew or NTP steps.",
    )
    t_wall: float = Field(
        description="Unix epoch seconds (float) on the emitting node. Comparable across nodes only after applying island_start.clock_offset_ns.",
    )
    t_mono_ns: int = Field(
        description="time.monotonic_ns() on the emitting node. Origin is node-local; differences are meaningful only within one emitter.",
    )
    island_id: int | None = Field(
        default=None,
        description="Island this record concerns. Null for whole-run master records; required on every record an island writes.",
    )
    generation: int | None = Field(
        default=None,
        description="Logical generation on island_id at emit time. Null for whole-run master records; required on every record an island writes.",
    )
    node_id: str | None = Field(
        default=None,
        description="Container id or hostname of the physical node, for joining a record against the container it ran in (`docker ps`) and against per-node device metrics.",
    )

    def to_json_line(self) -> str:
        """Serialise to a single JSON Lines record (no trailing newline)."""
        return self.model_dump_json(exclude_none=True)


class IslandEvent(BaseEvent):
    """A record written by an island, which always says which island and at what generation."""

    island_id: int = Field(description="Island that wrote this record.")
    generation: int = Field(
        description="The island's logical generation when the record was written. Islands are asynchronous: equal generation numbers on two islands do NOT imply the same wall-clock moment.",
    )
