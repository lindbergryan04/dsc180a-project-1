# dsc180a-project-1

UCSD DSC 180 group capstone (mentors at General Atomics and SDSC). We build
machine-learning surrogates for TGLF, a quasilinear plasma turbulence code.
The surrogates predict three fluxes: ion heat `Q_i`, electron heat `Q_e`, and
electron particle flux `Gamma_e`.

- **Quarter 1 (done):** compare surrogates (MLPs, ensembles, XGBoost, random
  forests) on accuracy, cost, and uncertainty, with DIII-D as a case study.
  The task specs are in `tasks/` and the report is in `quarter_1_report/`.
- **Quarter 2 (next):** a neural-network correction that moves TGLF
  predictions toward about 300 nonlinear CGYRO cases. See
  `quarter_2_proposal/`.

`README.md` covers layout and how to reproduce each person's results.
`DATA.md` covers datasets and paths. Read those before you guess.

## Quarter 2 proposal (due Fri Dec 4, Gradescope)
Full requirements: `quarter_2_proposal/Q2_PROPOSAL_SPEC.md`. Three parts,
5% of the DSC 180A grade each:

| Part | Who submits | Format | Graded by |
| --- | --- | --- | --- |
| Written proposal | Group | PDF from the course LaTeX template (Overleaf) | Mentor |
| Schedule | Group | Separate PDF, any format | Mentor |
| Elevator pitch | Each student | Dry run at TA check-in, then YouTube link | TA |

**Written proposal checklist** (broad to narrow, like a paper introduction):
1. Context for a general audience: why the problem matters and deserves
   10 weeks. Readable by family, methodology staff, hiring managers.
2. Problem statement for a domain expert: narrow, precise, ideally
   mathematical. Covers prior work on this exact problem, where it fell
   short, and the gap this project fills. Names specific methods.
3. Primary output: report/paper, website, or application (the other is
   still required). Say how analyses will be communicated, or how generated
   data will be analyzed.
4. Feasibility: for any data not used in Q1, show the group can get it, it
   holds the needed information, it has enough quantity and quality, and
   compute is available. Best shown by obtaining the data and running a
   preliminary analysis now.
5. Enough detail for the mentor to judge whether the goals are realistic in
   the time available. Nothing in it should surprise the mentor.

**Schedule checklist:** 6 to 7 weeks of the 10-week quarter; a grid of
members by weeks, each cell one person's deliverable for that week; a broad
split of responsibilities; about 11 hours per person per week. Tasks must be
specific enough that no task repeats across weeks ("EDA" alone fails).

**General rubric** (written proposal and schedule):

| Grade | Criteria |
| --- | --- |
| A (4.0) | Accomplishes the task accurately, completely, and clearly. Written component is concise, at the appropriate level, and correct. |
| B (3.0) | Accomplishes the task well but lacks some completeness or clarity. Written component is logical and generally correct but lacks clarity or accuracy. |
| C (2.0) | Task somewhat accomplished; lacks significantly in completeness and clarity. Written component lacks substantial clarity or correctness. |
| F (0.0) | Task largely unaccomplished. Written component lacks the information needed to understand the work. |

## Layout and ownership
- `notebooks/<name>/taskN/` holds each member's work: `ryan`, `sbhatnagar`
  (Sweekrit), `jscalderon` (Joey), and `aryan`. **Edit only the folder of the
  person you are working with.** Read teammates' folders but don't change
  them. Ask if you aren't sure whose session this is.
- `src/` holds shared helpers (`tglf_parser.py`, `d3d_profile.py`). Changes
  there affect everyone, so keep them backward compatible.
- The docs (`README.md`, `DATA.md`, `REFERENCES.md`, the report `.tex`) are
  shared. Edit them when asked. Update the README when the commands or
  outputs it describes change.

## Environment
- Python 3.12 in a `.venv` at the repo root:
  `python -m pip install -r requirements.txt`. Torch is CPU only.
- Versions are pinned. Don't add or upgrade a dependency without asking.
  If one is agreed, pin it in `requirements.txt`.
- TGLF and CGYRO runs need a GACODE install (we use DSMLP). They don't work
  locally.
- Reports build with `latexmk` from their own folder. Build files go to a
  gitignored `build/`.

## Data rules
- Datasets live in a gitignored `data/` folder (see `DATA.md`). Never commit
  raw data, archives, or model weights (`*.pt`, `*.joblib`, and so on). Small
  parsed CSV tables in the notebook folders *are* committed.
- Never modify raw downloaded files. Write derived tables to a new file.
- Despite its name, the `SAT3_dataset` TGLF runs use the **SAT2** saturation
  rule.

## DS/ML practices
- **Splits:** fit any scaler, imputer, or feature selection on the training
  split only. Tune on validation and touch test only for the final numbers.
  Keep out-of-range data (`scan_db_outside`) and DIII-D data as separate
  evaluation sets, not training data.
- **Reproducibility:** fix seeds (the team uses `42`, and `42` to `46` for
  ensembles). Prefer deterministic torch and single-threaded XGBoost when
  timing or comparing. Notebooks must run top to bottom on a fresh kernel.
- **Baselines:** report a simple baseline next to every model. Report each
  flux separately, since `Q_i`, `Q_e`, and `Gamma_e` have very different
  scales.
- **Uncertainty:** when you report intervals, check their coverage on held-out
  data (for example, whether 90% intervals cover about 90%).
- **Physics sanity:** fluxes can be negative or heavy-tailed. Flag anything
  that looks odd instead of silently clipping or dropping it.
- **Numbers:** never retype metrics by hand into the report or README. Copy
  them from the saved outputs or tables. Never claim a result without running
  the code that produces it.
- **Paths:** keep paths relative to the task folder or the repo root, with an
  environment-variable override for large data (for example `SAT3_DIR`). No
  absolute paths to someone's machine.
- **Code:** put reusable logic in `.py` modules and keep notebooks for
  running and plotting. Don't duplicate helpers that already exist in `src/`.

## AI use
`AI_USE.md` is our course AI-use statement. The team chooses the models and
analyses and interprets the results. Keep work consistent with it, and tell
the user when a request would change what it says.

## Git
- Work on `main`, pull before you start, and keep commits scoped to one
  person's folder or one shared change. Commit only when asked.
