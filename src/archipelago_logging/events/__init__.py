"""Typed event models for the Archipelago standardized log format (JSON Lines)."""

from __future__ import annotations

from typing import Annotated, Any, Union

from pydantic import Field, TypeAdapter

from .base import BaseEvent, DiagnosticLevel, EventType, Operator, RecordKind, TerminationReason
from .base import IslandEvent as IslandEvent
from .lifecycle import DiagnosticEvent, IslandEndEvent, IslandStartEvent, RunEndEvent, RunStartEvent
from .search import EvaluationEvent, GenerationEndEvent, MigrationArriveEvent, MigrationSendEvent

__all__ = [
    "EventType",
    "RecordKind",
    "Operator",
    "TerminationReason",
    "DiagnosticLevel",
    "BaseEvent",
    "RunStartEvent",
    "IslandStartEvent",
    "EvaluationEvent",
    "GenerationEndEvent",
    "MigrationSendEvent",
    "MigrationArriveEvent",
    "IslandEndEvent",
    "RunEndEvent",
    "DiagnosticEvent",
    "AnyEvent",
    "EVENT_MODELS",
    "parse_event",
]


AnyEvent = Annotated[
    Union[
        RunStartEvent,
        IslandStartEvent,
        EvaluationEvent,
        GenerationEndEvent,
        MigrationSendEvent,
        MigrationArriveEvent,
        IslandEndEvent,
        RunEndEvent,
        DiagnosticEvent,
    ],
    Field(discriminator="type"),
]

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

_ADAPTER: TypeAdapter[Any] = TypeAdapter(AnyEvent)


def parse_event(record: dict[str, Any]) -> BaseEvent:
    """Validate one decoded JSON object into its typed event model."""
    return _ADAPTER.validate_python(record)
