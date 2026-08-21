# Experiment workflow

Every UDCAT experiment uses `experiments/runner.py`. The runner writes one
immutable run directory under `experiments/runs/` containing:

- `experiment_meta.json`: preset, budget, seed, scenario, Git revision and environment;
- `frame_log.csv` and `frame_log.jsonl`: identical per-frame raw records;
- `summary_statistics.json`: retention, RMSE, recovery, uncertainty and compute cost;
- `anomalies.json`: NIS gate violations and other frame indices.

Examples:

```bash
python -m experiments.runner full_udcat --scenario mixed --budget-ms 10 --frames 600
python -m experiments.analysis experiments/runs/<run-directory>
```

The run directory is intentionally ignored by Git. Calibration and evaluation
data must use different run roots and must never be mixed after collection.
