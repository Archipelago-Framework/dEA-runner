"""Host and benchmark details recorded at the start of a run."""

from __future__ import annotations

import hashlib
import os
import platform
from pathlib import Path
from typing import Any

from benchmarks.base import REPOSITORY_ROOT

from .config import RunConfig


def host_facts() -> dict[str, Any]:
    """Machine facts recorded once in ``run_start.host``."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
    }


def dataset_provenance(config: RunConfig) -> dict[str, Any]:
    """Identify the benchmark instance this run actually used."""
    from algorithms.gp import DEFAULT_FUNCTION_SET, DEFAULT_MAX_DEPTH, function_names
    from benchmarks.registry import create_problem

    provenance: dict[str, Any] = {"benchmark": config.benchmark}
    try:
        problem = create_problem(config.benchmark, config.benchmark_params)
    except Exception as exc:
        provenance["error"] = repr(exc)
        return provenance

    described = problem.describe()
    provenance.update(
        {
            "name": described.get("instance_name", described.get("name")),
            "domain": described.get("domain"),
            "source": described.get("instance_source", "definition"),
            "maximising": described.get("maximising"),
            "known_optimum": described.get("known_optimum"),
        }
    )
    definition = problem.definition()
    if definition is not None:
        if definition["type"] == "symbolic-regression":
            params = config.algorithm_params
            definition["primitives"] = function_names(params.get("function_set", DEFAULT_FUNCTION_SET))
            definition["max_depth"] = int(params.get("max_depth", DEFAULT_MAX_DEPTH))
        provenance["problem"] = definition

    instance_file = config.benchmark_params.get("instance_file") or config.benchmark_params.get("csv_path")
    if instance_file:
        path = Path(instance_file)
        if not path.is_absolute():
            path = REPOSITORY_ROOT / path
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            provenance["instance_file"] = str(path)
            provenance["instance_sha256"] = digest
            provenance["instance_bytes"] = path.stat().st_size
    return provenance
