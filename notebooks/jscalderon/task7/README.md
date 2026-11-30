# Task 7: Second-discharge transfer

[Executed notebook](01_second_discharge_transfer.ipynb) evaluates the frozen Task 6 ensemble on DIII-D shot 193870, then compares wider-range training and added q/shear features. An extra six-input control uses the same q/shear-varied cases as the eight-input model.

All training, early stopping, and interval calibration use shot 128913 only. The 13 nominal and 517 usable varied second-discharge cases are reported separately. Completed mentor-shared simulations supply the wider/q/shear labels; no new physics runs were generated here.

`results/` contains transfer errors, coverage, radius breakdowns, input-range checks, and geometry comparisons. `graphics/` contains final plots.

Run `task7` using `../task5/run_tasks.py` after Task 6; see the [shared instructions](../task5/README.md). Further changes based on these results require a new independent final test.
