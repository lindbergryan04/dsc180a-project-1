# dsc180a-project-1

UCSD DSC 180 group capstone (mentors at General Atomics and SDSC). We build
machine-learning surrogates for TGLF, a quasilinear plasma turbulence code.
The surrogates predict three fluxes: ion heat `Q_i`, electron heat `Q_e`, and
electron particle flux `Gamma_e`.

- **Quarter 1 (done):** compare surrogates (MLPs, ensembles, XGBoost, random
  forests) on accuracy, cost, and uncertainty, with DIII-D as a case study.
  The task specs are in `tasks/` and the report is in `quarter_1_report/`.
- **Quarter 2 (next):** a neural-network correction that moves TGLF
  predictions toward nonlinear CGYRO: 654 cases from Jeff Candy's CGYRO
  database (several devices, not DIII-D alone) plus the 43 SAT3 cases. See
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

## Writing audit (reports and proposals)
When asked to audit or revise a report section, check it against these rules. Report each
problem as the rule it breaks plus the location, propose the fix, and apply it only after
the user agrees. Never change a number while rewording; copy values from the existing text
or the saved outputs.

**Structure**
1. Methods and Results mirror each other: same order, same subsection titles, and a
   "Results: Section X" / "Setup: Section Y" link at each pair.
2. Sections follow the order of the work. Shared methods (protocol, intervals) come first;
   stages follow in sequence.
3. Each section states the question it answers. Each Methods subsection opens with a goal
   sentence; each Results subsection opens with a bold one-line answer.
4. Side studies that the main argument does not depend on go to the appendix. The main
   text keeps only the result it cites, with a pointer to the appendix.

**Form: lists and tables before paragraphs**
5. A procedure is a numbered list of steps with bold step names, in the order performed.
6. A set of settings (architecture, training, data split) is a two-column table.
7. A comparison of several items across several attributes is a table.
8. Table cells hold short values. Explanations go in the caption or the text. When rows
   use different units (percentages next to absolute differences), state the unit in the
   row or a row-group label, not only in the caption, and write intervals as [low, high].
9. A number shown in a figure or table is not repeated in the prose; point to it instead.

**Names and terms**
10. Use a meaningful name instead of an identifier ("first discharge", not "shot 128913").
    Give the identifier once, where the name is defined.
11. Pair internal labels with what they mean ("per-flux specialists (Stage 5)").
12. Define each technical term once, in the Key terms table, and point there.
13. Say what a count refers to ("four pairs of activation functions", not "four pairs").
14. Remove team-internal wording ("our table", "team B's later release") and details a
    reader cannot use, such as random seeds.

**Figures and diagrams**
15. Draw a diagram only for structure that prose cannot show well, such as a
    two-dimensional experiment design. Simple flows are numbered steps instead.
16. Label diagrams in place: table-style axis headers, cells that state their meaning, and
    color plus letter badges to link regions to text. Avoid floating annotations.
17. Captions use the body font at a smaller size; figure text uses the plots' sans-serif.

**Accuracy**
18. A rewrite must not add facts. If a clearer sentence needs an inference, flag it for the
    teammate who did the work instead of stating it.

## AI use
`AI_USE.md` is our course AI-use statement. The team chooses the models and
analyses and interprets the results. Keep work consistent with it, and tell
the user when a request would change what it says.

## Git
- Work on `main`, pull before you start, and keep commits scoped to one
  person's folder or one shared change. Commit only when asked.
