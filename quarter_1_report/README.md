# Quarter 1 report

`Q1_Final_Report.tex` is the final report and `Q1_Final_Report.pdf` its compiled copy, the
file submitted to Gradescope.

| File | Purpose |
| --- | --- |
| `Q1_Final_Report.tex`, `reference.bib` | Report source and references. |
| `final_figures/` | Figures the report includes, plus the source of the Stage 6 diagram. |
| `make_figures.py` | Draws the data figures from result tables committed under `notebooks/`; nothing is retrained. |
| `style/` | Unchanged course formatting files. |
| `Q1_PROJECT_SPEC.md` | The assignment's requirements. |

## Build

From the repository root, with XeLaTeX, BibTeX, and latexmk installed:

```sh
python quarter_1_report/make_figures.py
cd quarter_1_report && latexmk Q1_Final_Report.tex
```

`latexmkrc` selects XeLaTeX and sends intermediates to `build/`, which is gitignored. The
course style uses XCharter and Arial, with Fira Code for code text; without Fira Code the
report falls back to Latin Modern Mono. For Overleaf, upload `Q1_Final_Report.tex`,
`reference.bib`, `final_figures/`, and `style/`, and select XeLaTeX as the compiler.

## Coverage versus prediction error

The final report includes Joseph's Task 6 support diagnostic, drawn from the committed `notebooks/jscalderon/task6/results/support_error_*.csv` tables. `make_figures.py` regenerates its figure and LaTeX metric values from those tables. To rebuild the diagnostic tables themselves, first reproduce Joey's Task 6 and run `python notebooks/jscalderon/task6/analyze_support.py`. This uses frozen model outputs and does not retrain a model.
