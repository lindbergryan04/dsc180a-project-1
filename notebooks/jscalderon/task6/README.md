# Task 6: Learning curves and data coverage

[Executed notebook](01_learning_curves_and_data_coverage.ipynb) tests four training sizes, three network widths, and three training draws. Every model is a three-network ensemble using the Task 5-selected depth and target transforms. Width choices use validation only; interval calibration is separate.

`results/` records all 36 ensemble runs, learning curves, width selections, radius/input diagnostics, and tentative sample-scaling estimates. `graphics/` contains the plots. Exact intermediate radii are held out of training.

Run `task6-train` then `task6-score` using `../task5/run_tasks.py`; see the [shared reproduction instructions](../task5/README.md). Saved results make the notebook readable without raw data or checkpoints.

Distances diagnose sparse support; held-out errors diagnose poor predictions. Sample-scaling estimates are exploratory and do not establish that more data can overcome numerical error or missing physics.
