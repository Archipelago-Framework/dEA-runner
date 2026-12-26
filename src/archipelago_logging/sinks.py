from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .events import RecordKind


@dataclass
class SinkStats:
    written: int = 0
    errors: int = 0
    last_error: str | None = None


# A sink never drops a record.
# It makes write wait when it can't keep up and raises when it can't deliver.
class Sink(ABC):
    def __init__(self) -> None:
        self.stats = SinkStats()

    @abstractmethod
    def write(self, line: str, kind: RecordKind) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass
