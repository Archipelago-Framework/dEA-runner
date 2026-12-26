from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from benchmarks.knapsack import load_knapsack_file
from benchmarks.registry import create_problem
from benchmarks.symbolic import REAL_REGRESSION_DATASETS
from benchmarks.tsp import load_tsplib_file
from orchestrator.provenance import dataset_provenance
from service.presets import load_presets


def _data_root(repository_root):
    return repository_root / "data"


def _manifest(repository_root) -> dict:
    path = _data_root(repository_root) / "MANIFEST.json"
    if not path.exists():
        pytest.fail("data/MANIFEST.json is missing; restore it from git")
    return json.loads(path.read_text())


def _require(repository_root, relative: str):
    path = _data_root(repository_root) / relative
    if not path.exists():
        pytest.fail(f"{relative} is missing from data/; restore it from git")
    return path


def test_manifest_checksums_match_the_files_on_disk(repository_root):
    manifest = _manifest(repository_root)
    assert manifest["files"], "manifest is empty"

    for relative, entry in manifest["files"].items():
        path = _data_root(repository_root) / relative
        assert path.exists(), f"{relative} is in the manifest but missing on disk"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"{relative} does not match its recorded checksum"
        assert path.stat().st_size == entry["bytes"]


@pytest.mark.parametrize(
    ("name", "cities", "edge_weight_type"),
    [
        ("eil51.tsp", 51, "EUC_2D"),
        ("berlin52.tsp", 52, "EUC_2D"),
        ("att48.tsp", 48, "ATT"),
        ("kroA100.tsp", 100, "EUC_2D"),
    ],
)
def test_real_tsplib_instances_parse(repository_root, name, cities, edge_weight_type):
    instance = load_tsplib_file(_require(repository_root, f"tsp/{name}"))
    assert instance.n == cities
    assert instance.edge_weight_type == edge_weight_type
    assert instance.distances.shape == (cities, cities)
    assert np.allclose(instance.distances, instance.distances.T), "symmetric TSP"
    assert np.all(np.diag(instance.distances) == 0)
    assert np.all(instance.distances >= 0)


def test_a_real_instance_produces_tour_lengths_near_the_known_optimum(repository_root):
    problem = create_problem("tsp", {"instance_file": str(_require(repository_root, "tsp/berlin52.tsp"))})
    rng = np.random.default_rng(0)
    assert problem.known_optimum == 7542
    lengths = [problem.evaluate(problem.random_solution(rng)).fitness for _ in range(20)]
    assert all(length > 7542 for length in lengths)
    assert min(lengths) < 100_000


def test_att48_uses_the_pseudo_euclidean_rule(repository_root):
    instance = load_tsplib_file(_require(repository_root, "tsp/att48.tsp"))
    assert instance.coordinates is not None
    a, b = instance.coordinates[0], instance.coordinates[1]
    euclidean = float(np.hypot(*(a - b)))
    assert instance.distances[0, 1] < euclidean, "ATT distances are scaled down by sqrt(10)"


@pytest.mark.parametrize(
    ("name", "items"),
    [
        ("uncorrelated_n100_R1000.kp", 100),
        ("weakly_correlated_n100_R1000.kp", 100),
        ("strongly_correlated_n100_R1000.kp", 100),
    ],
)
def test_real_knapsack_instances_parse(repository_root, name, items):
    instance = load_knapsack_file(_require(repository_root, f"knapsack/{name}"))
    assert instance.n == items
    assert np.all(instance.weights > 0)
    assert np.all(instance.values > 0)
    ratio = instance.capacity / instance.weights.sum()
    assert 0.3 < ratio < 0.7


def test_a_real_knapsack_instance_drives_a_problem(repository_root):
    path = _require(repository_root, "knapsack/strongly_correlated_n100_R1000.kp")
    problem = create_problem("knapsack", {"instance_file": str(path)})
    assert problem.maximising
    assert problem.dimension == 100
    assert (problem.instance.values[0], problem.instance.weights[0]) == (945, 845)

    empty = problem.evaluate(np.zeros(100, dtype=np.int8))
    assert empty.fitness == 0.0 and empty.feasible

    everything = problem.evaluate(np.ones(100, dtype=np.int8))
    assert not everything.feasible
    assert everything.objective > everything.fitness


@pytest.mark.parametrize("name", sorted(REAL_REGRESSION_DATASETS))
def test_real_regression_datasets_load(repository_root, name):
    spec = REAL_REGRESSION_DATASETS[name]
    _require(repository_root, spec["path"].split("data/", 1)[1])

    problem = create_problem(name, {})
    assert problem.x.ndim == 2
    assert problem.x.shape[0] == problem.y.shape[0] == {"yacht": 308, "airfoil": 1503}[name]
    assert problem.x.shape[1] == len(problem.variable_names)
    assert np.all(np.isfinite(problem.x)) and np.all(np.isfinite(problem.y))
    assert not problem.maximising


def test_official_cec_shift_data_is_usable(repository_root):
    shift = _require(repository_root, "cec/shift_data_3.txt")
    problem = create_problem(
        "shifted_rotated",
        {"function": "rastrigin", "dimension": 10, "shift_file": str(shift)},
    )
    assert problem.lower[0] == -100.0 and problem.upper[0] == 100.0
    assert problem.evaluate(problem.shift).fitness == pytest.approx(0.0, abs=1e-8)
    assert problem.evaluate(np.zeros(10)).fitness > 1.0, "the optimum is no longer at the origin"


def test_a_shift_file_for_the_wrong_domain_is_rejected(repository_root):
    shift = _require(repository_root, "cec/shift_data_3.txt")
    with pytest.raises(ValueError, match="outside the domain"):
        create_problem(
            "shifted_rotated",
            {
                "function": "rastrigin",
                "dimension": 10,
                "shift_file": str(shift),
                "lower": -5.12,
                "upper": 5.12,
            },
        )


def test_a_rotation_file_that_is_not_orthogonal_is_rejected(tmp_path):
    path = tmp_path / "not_a_rotation.txt"
    matrix = np.eye(4) * 2.0
    np.savetxt(path, matrix)
    with pytest.raises(ValueError, match="not an orthogonal matrix"):
        create_problem(
            "shifted_rotated",
            {"function": "sphere", "dimension": 4, "rotation_file": str(path)},
        )


def test_a_genuine_rotation_file_is_accepted(tmp_path):
    path = tmp_path / "rotation.txt"
    rng = np.random.default_rng(0)
    q, r = np.linalg.qr(rng.standard_normal((6, 6)))
    np.savetxt(path, q * np.sign(np.diag(r)))
    problem = create_problem(
        "shifted_rotated",
        {"function": "sphere", "dimension": 6, "rotation_file": str(path)},
    )
    assert np.allclose(problem.rotation @ problem.rotation.T, np.eye(6), atol=1e-9)


_RUN_ID = "run-20261214T000000Z-0123abcd"


# A preset that loses its problem definition silently loses its Optima in the dashboard.
@pytest.mark.parametrize("name", sorted(load_presets()))
def test_every_preset_logs_its_problem_definition(name):
    problem = dataset_provenance(load_presets()[name].build(_RUN_ID, {}))["problem"]

    assert problem["type"]
    json.dumps(problem, allow_nan=False)


@pytest.mark.parametrize(
    ("name", "field", "file"), [("DE_Rastrigin", "shift", "cec/shift_data_3.txt"), ("GP_Yacht", "instance", "regression/yacht_hydrodynamics.data")]
)
def test_a_preset_logs_the_checksum_of_its_data_file(repository_root, name, field, file):
    datasets = dataset_provenance(load_presets()[name].build(_RUN_ID, {}))

    assert datasets[f"{field}_sha256"] == _manifest(repository_root)["files"][file]["sha256"]


def test_the_gp_definition_takes_the_function_set_and_depth_the_run_uses():
    config = load_presets()["GP_Nguyen7"].build(_RUN_ID, {})
    config = config.model_copy(update={"algorithm_params": {**config.algorithm_params, "function_set": "arithmetic", "max_depth": 9}})

    problem = dataset_provenance(config)["problem"]

    assert (problem["primitives"], problem["max_depth"]) == (["add", "sub", "mul", "div"], 9)
