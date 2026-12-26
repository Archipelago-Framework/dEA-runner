# Benchmark data

The runner ships these files so every checkout uses the same instances offline. [MANIFEST.json](MANIFEST.json) lists the source URL, size and SHA-256 of each file. Update the manifest when adding an instance and verify it with `uv run pytest tests/unit/test_datasets.py`.

| Directory | Data | Source |
| --- | --- | --- |
| [tsp](tsp) | ATT48, Berlin52, Eil51 and KroA100 | Reinelt, TSPLIB |
| [knapsack](knapsack) | Three 100-item instances with different value and weight correlations | Pisinger's families from kplib |
| [regression](regression) | Yacht Hydrodynamics and Airfoil Self-Noise | UCI Machine Learning Repository |
| [cec](cec) | Function 3 shift vector used by the shifted Rastrigin preset | CEC2017 |

The runner records a file checksum in `run_start.datasets` for an explicit `instance_file` or `csv_path`. Use the manifest for the bundled Yacht data and the Rastrigin shift vector. The Nguyen-7 preset generates its samples from the configured instance seed.
