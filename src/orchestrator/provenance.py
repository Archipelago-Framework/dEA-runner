from __future__ import annotations

import hashlib
import os
import platform
from typing import Any

from algorithms.gp import DEFAULT_FUNCTION_SET, DEFAULT_MAX_DEPTH, function_names
from benchmarks.base import resolve_instance_path
from benchmarks.registry import create_problem
from benchmarks.symbolic import REAL_REGRESSION_DATASETS

from .config import RunConfig


def host_facts() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
    }


def dataset_provenance(config: RunConfig) -> dict[str, Any]:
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

    params = config.benchmark_params
    built_in = REAL_REGRESSION_DATASETS.get(str(params.get("benchmark", config.benchmark)).lower(), {})
    files = {
        "instance": params.get("instance_file") or params.get("csv_path") or built_in.get("path"),
        "shift": params.get("shift_file"),
        "rotation": params.get("rotation_file"),
    }
    for kind, file in files.items():
        if file:
            path = resolve_instance_path(file)
            provenance[f"{kind}_file"] = str(path)
            provenance[f"{kind}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            provenance[f"{kind}_bytes"] = path.stat().st_size
    return provenance
