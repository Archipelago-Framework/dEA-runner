from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable


def wall_now() -> float:
    return time.time()


def mono_ns() -> int:
    return time.monotonic_ns()


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class ClockOffset:
    offset_ns: int
    rtt_ns: int
    samples: int


def measure_clock_offset(
    probe: Callable[[], float],
    samples: int = 5,
) -> ClockOffset:
    best: ClockOffset | None = None
    for _ in range(max(1, samples)):
        t0 = time.time()
        t_ref = probe()
        t1 = time.time()
        rtt_ns = int((t1 - t0) * 1e9)
        offset_ns = int((t_ref - (t0 + t1) / 2.0) * 1e9)
        if best is None or rtt_ns < best.rtt_ns:
            best = ClockOffset(offset_ns=offset_ns, rtt_ns=rtt_ns, samples=0)
    assert best is not None
    return ClockOffset(offset_ns=best.offset_ns, rtt_ns=best.rtt_ns, samples=samples)
