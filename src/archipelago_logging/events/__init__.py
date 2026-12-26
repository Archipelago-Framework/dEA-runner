from __future__ import annotations

from .base import BaseEvent, EventType, IslandEvent, Operator, RecordKind, TerminationReason
from .lifecycle import DiagnosticEvent, IslandEndEvent, IslandStartEvent, RunEndEvent, RunStartEvent
from .search import EvaluationEvent, GenerationEndEvent, MigrationArriveEvent, MigrationSendEvent

__all__ = [
    "EventType",
    "RecordKind",
    "Operator",
    "TerminationReason",
    "BaseEvent",
    "IslandEvent",
    "RunStartEvent",
    "IslandStartEvent",
    "EvaluationEvent",
    "GenerationEndEvent",
    "MigrationSendEvent",
    "MigrationArriveEvent",
    "IslandEndEvent",
    "RunEndEvent",
    "DiagnosticEvent",
    "EVENT_MODELS",
]


# The docs site's record reference is generated from this mapping.
EVENT_MODELS: dict[str, type[BaseEvent]] = {
    EventType.RUN_START.value: RunStartEvent,
    EventType.ISLAND_START.value: IslandStartEvent,
    EventType.EVALUATION.value: EvaluationEvent,
    EventType.GENERATION_END.value: GenerationEndEvent,
    EventType.MIGRATION_SEND.value: MigrationSendEvent,
    EventType.MIGRATION_ARRIVE.value: MigrationArriveEvent,
    EventType.ISLAND_END.value: IslandEndEvent,
    EventType.RUN_END.value: RunEndEvent,
    EventType.DIAGNOSTIC.value: DiagnosticEvent,
}
