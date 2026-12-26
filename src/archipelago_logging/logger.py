from __future__ import annotations

import threading
from typing import Any

from .clock import mono_ns, wall_now
from .events import (
    BaseEvent,
    DiagnosticEvent,
    EvaluationEvent,
    GenerationEndEvent,
    IslandEndEvent,
    IslandStartEvent,
    MigrationArriveEvent,
    MigrationSendEvent,
    RecordKind,
    RunEndEvent,
    RunStartEvent,
)
from .genome import EncodedGenome
from .sinks import Sink


class EventLogger:
    def __init__(
        self,
        run_id: str,
        emitter: str,
        sink: Sink,
        *,
        island_id: int | None = None,
        node_id: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.emitter = emitter
        self.sink = sink
        self.island_id = island_id
        self.node_id = node_id

        self._seq = 0
        self._lock = threading.RLock()
        self._eval_index = 0

    def flush(self) -> None:
        self.sink.flush()

    def close(self) -> None:
        self.sink.close()

    def emit(self, model: type[BaseEvent], **fields: Any) -> BaseEvent:
        fields.setdefault("island_id", self.island_id)
        fields.setdefault("node_id", self.node_id)

        with self._lock:
            fields["run_id"] = self.run_id
            fields["emitter"] = self.emitter
            fields["seq"] = self._seq
            fields["t_wall"] = wall_now()
            fields["t_mono_ns"] = mono_ns()

            event = model(**fields)
            self._seq += 1
            self.sink.write(event.to_json_line(), RecordKind.of(event.type))

        return event

    def run_start(self, **fields: Any) -> RunStartEvent:
        return self.emit(RunStartEvent, **fields)

    def island_start(self, **fields: Any) -> IslandStartEvent:
        return self.emit(IslandStartEvent, **fields)

    def island_end(self, **fields: Any) -> IslandEndEvent:
        return self.emit(IslandEndEvent, **fields)

    def run_end(self, **fields: Any) -> RunEndEvent:
        return self.emit(RunEndEvent, **fields)

    def evaluation(
        self,
        *,
        individual_id: str,
        operator: str,
        fitness: float,
        generation: int,
        genome: EncodedGenome,
        parent_ids: list[str] | None = None,
        **fields: Any,
    ) -> EvaluationEvent:
        with self._lock:
            event = self.emit(
                EvaluationEvent,
                individual_id=individual_id,
                parent_ids=list(parent_ids or []),
                operator=operator,
                fitness=float(fitness),
                generation=generation,
                eval_index=self._eval_index,
                genome_encoding=genome.encoding.value,
                genome_hash=genome.genome_hash,
                genome_repr=genome.genome_repr,
                genome_repr_mode=genome.genome_repr_mode.value,
                genome_precision_decimals=genome.precision_decimals,
                genome_dim=genome.dim,
                **fields,
            )
            self._eval_index += 1
        return event

    def generation_end(self, **fields: Any) -> GenerationEndEvent:
        return self.emit(GenerationEndEvent, **fields)

    def migration_send(self, **fields: Any) -> MigrationSendEvent:
        return self.emit(MigrationSendEvent, **fields)

    def migration_arrive(self, **fields: Any) -> MigrationArriveEvent:
        return self.emit(MigrationArriveEvent, **fields)

    def diagnostic(
        self,
        message: str,
        level: str = "info",
        **context: Any,
    ) -> DiagnosticEvent:
        return self.emit(DiagnosticEvent, message=message, level=level, context=context)
