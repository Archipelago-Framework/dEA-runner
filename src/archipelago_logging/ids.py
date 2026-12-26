from __future__ import annotations

import itertools
import re
import time


# Container names are built from the last 8 characters, so the shape matters.
def check_run_id(run_id: str) -> str:
    match = re.match(r"^run-(\d{8}T\d{6}Z)-[0-9a-f]{8}$", run_id)
    try:
        valid = match is not None and bool(time.strptime(match.group(1), "%Y%m%dT%H%M%SZ"))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            f"run_id {run_id!r} must look like run-YYYYMMDDTHHMMSSZ-xxxxxxxx: a valid UTC "
            "timestamp and 8 lowercase hex digits, e.g. run-20261026T120000Z-0123abcd"
        )
    return run_id


class IndividualIdMinter:
    __slots__ = ("_island_id", "_counter")

    def __init__(self, island_id: int) -> None:
        self._island_id = int(island_id)
        self._counter = itertools.count()

    def mint(self, generation: int) -> str:
        return f"i{self._island_id:02d}-g{int(generation):06d}-n{next(self._counter):09d}"


class MigrationIdMinter:
    __slots__ = ("_counter",)

    def __init__(self) -> None:
        self._counter = itertools.count()

    def mint(self, source_island: int, dest_island: int) -> str:
        return f"mig-{int(source_island):02d}-{int(dest_island):02d}-{next(self._counter):06d}"
