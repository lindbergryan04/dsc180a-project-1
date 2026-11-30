# Reports

## Final Quarter 1 report

`final_report.tex` is the final report and `final_report.pdf` its compiled copy. Its data
figures (`final_figures/`) are drawn by `make_figures.py` from result tables committed under
`notebooks/`; nothing is retrained. Rebuild from the repository root (`latexmkrc` selects
XeLaTeX and sends intermediates to `build/`):

```sh
python quarter_1_report/make_figures.py
cd quarter_1_report && latexmk final_report.tex
```

## Checkpoint draft

`report.tex` is the working checkpoint paper and `report.pdf` is its compiled
preview. Both use the supplied course template, whose formatting files are in
`style/`.

The draft includes an abstract, introduction and literature review, relevant
data, methods, preliminary results, and a discussion with remaining work.
It describes completed experiments in research-paper prose. Section 4 separates
the group's proposed model comparisons from the mentor's planned DIII-D study.
Drafting instructions are kept out of the paper.

The report centers on exploring, developing, and comparing surrogate methods.
Uncertainty is part of evaluation and DIII-D is a case study. It retains the
title Ryan accepted. The current results cover the experiments documented in
Ryan's notebooks; they do not establish a final ranking of all group methods.

## Files

| File | Purpose |
| --- | --- |
| `report.tex` | Editable report source. |
| `report.pdf` | Compiled checkpoint preview. |
| `reference.bib` | References for both reports. |
| `figures/learning_curves.png` | Existing notebook figure, extracted unchanged. |
| `style/` | Unchanged course formatting files. |

## Build

From the repository root, with XeLaTeX, BibTeX, and latexmk installed:

```sh
cd quarter_1_report
latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex
```

The output is `report.pdf`; `latexmkrc` sends build intermediates to `build/`, which is gitignored. The course style uses XCharter and Arial, with
Fira Code for code text. The draft falls back to Latin Modern Mono if Fira Code
is unavailable. A minimal TeX installation may need additional packages used
by the course style. For Overleaf, upload `report.tex`, `reference.bib`,
`figures/`, and `style/`, and select XeLaTeX as the compiler.

## Evidence and review

The report uses saved notebook outputs and
records qualifications about model selection and test reuse.

Before submission, consolidate the other members' experiments, confirm author
names and the mentor-approved scope, and review all claims as a group. Code
reproducibility still needs separate work on the shared dependencies, helpers,
and model artifacts. A compiled report does not establish that the code can
be reproduced from this repository.

## Coverage versus prediction error

The final report includes Joseph's Task 6 support diagnostic, drawn from the committed `notebooks/jscalderon/task6/results/support_error_*.csv` tables. `make_figures.py` regenerates its figure and LaTeX metric values from those tables. To rebuild the diagnostic tables themselves, first reproduce Joey's Task 6 and run `python notebooks/jscalderon/task6/analyze_support.py`. This uses frozen model outputs and does not retrain a model.
