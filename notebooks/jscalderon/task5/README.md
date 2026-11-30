# Task 5: DIII-D surrogates with error bars

[Executed notebook](01_d3d_surrogate_with_intervals.ipynb): new fits extending Joey's Task 2 three-network GELU ensemble and Task 3 calibrated intervals. The Task 4 team table includes Joey's verified 1,000 seed-3 cases. Targets are numerical TGLF, not CGYRO.

`results/` contains model selection, independent interval calibration, test metrics, quality audits, and source hashes. `graphics/` contains final plots. The notebook opens from saved results without raw data or trained weights.

## Reproduce Tasks 5–7

Use Joey's existing Python 3.12 environment described in the root README. Exact packages used are recorded in `results/run_manifest.json`; no dependencies were upgraded. Provide the two small profile archives and the 75,928-row Team B release in the paths listed in `DATA.md`. Historical Team B and our own team tables are read from their committed repository locations; teammates' files are never modified. `DSC_DATA_DIR` can override the raw/generated data directory.

From the repository root:

```sh
python notebooks/jscalderon/task5/run_tasks.py all
python notebooks/jscalderon/task5/reporting.py
python -m unittest discover -s notebooks/jscalderon/task5 -p test_workflow.py
```

Then run each notebook top to bottom to refresh its saved display. Individual stages are `prepare`, `task5`, `task6-train`, `task6-score`, and `task7`; run them in that order. `RUN_TRAINING=True` in a notebook reruns that task after its prerequisites.

Shared implementation is in `data_pipeline.py`, `ensemble.py`, and `run_tasks.py`. Training uses 60/15/10/15 train/validation/calibration/test partitions. Model weights and large forecast tables stay under ignored `data/generated/joey/tasks5_7/`.

The independent intermediate-radius tests reuse completed mentor-shared Team B simulations (1,186 usable cases); this analysis did not generate new TGLF runs. Audit the inputs before using a different release. Changing model code/settings requires a fresh generated-run directory, preventing accidental reuse of mismatched checkpoints.
