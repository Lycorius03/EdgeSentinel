# Experiment workflow

Every UDCAT experiment uses the shared entry point and writes a batch directory
under `experiments/runs/`. A batch may contain many sub-experiments and each
sub-experiment may contain many numbered repeats:

```text
batch_20260821T120000Z_realdata_grid/
├─ batch_meta.json
├─ realdata_summary.jsonl
└─ subexperiments/
   └─ full_udcat/
      └─ runs/
         ├─ run_0001_budget_ms-10.0_seed-42_source_run-run_1/
         └─ run_0002_budget_ms-10.0_seed-42_source_run-run_2/
```

Every run directory contains:

- `experiment_meta.json`: preset, budget, seed, scenario, Git revision and environment;
- `frame_log.csv` and `frame_log.jsonl`: identical per-frame raw records;
- `summary_statistics.json`: retention, RMSE, recovery, uncertainty and compute cost;
- `anomalies.json`: NIS gate violations and other frame indices.
- `run_meta.json`: batch, sub-experiment, repeat number and parameter values.

Examples:

```bash
python -m experiments.runner full_udcat --scenario mixed --budget-ms 10 --frames 600
python -m experiments.analysis experiments/runs/<run-directory>
```

The run directories are intentionally ignored by Git. A `.partial` artifact or
a batch without its expected run files means the run is incomplete and must not
be used for analysis. Calibration and evaluation data must use different batch
roots and must never be mixed after collection.
