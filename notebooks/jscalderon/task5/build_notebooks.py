"""Write concise, executable notebooks around the shared experiment code."""
from pathlib import Path
import nbformat as nbf
from data_pipeline import JOEY

def md(text):return nbf.v4.new_markdown_cell(text)
def code(text):return nbf.v4.new_code_cell(text)
SETUP='''from pathlib import Path
import sys, json
import pandas as pd
from IPython.display import display, Markdown, Image
REPO = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'notebooks/jscalderon').is_dir())
JOEY = REPO / 'notebooks/jscalderon'
sys.path.insert(0, str(JOEY / 'task5'))
import reporting
pd.set_option('display.max_columns', 15)
RUN_TRAINING = False  # Saved tables/figures make the notebook readable without raw data or model weights.
'''
CONTEXT='''These experiments extend **my Tasks 1–4**: controlled input scans (Task 1), the three-member deep GELU ensemble and target transformations (Task 2), calibrated ensemble intervals and extrapolation checks (Task 3), and my seed-3 DIII-D contribution (Task 4). They are new fits of my pipeline, not copies of a teammate's model scores. All targets here are **numerical TGLF SAT2 fluxes**, not CGYRO or experimental truth.'''
PROTOCOL='''**Data discipline.** Use 60% training, 15% model-selection validation, 10% interval calibration, and 15% final test, stratified by radius. Fit all transformations on training rows only. The larger release preserves earlier split membership by hashed physical inputs. Negative heat fluxes and nonfinite/other-resolution cases are audited and excluded; signed particle flux is retained. No second-discharge cases or intermediate-radius test cases enter fitting, tuning, or calibration. Intervals target marginal 90% coverage; local and out-of-distribution coverage may differ.'''
notebooks={}
notebooks['task5']=('01_d3d_surrogate_with_intervals.ipynb',[
 md('# Task 5 · DIII-D surrogates with error bars\n\n'+CONTEXT),
 md('## Run and reproduce\n\nRun all cells to inspect saved results. To retrain, install the dependencies listed in `README.md`, provide the course files from `DATA.md`, and set `RUN_TRAINING=True`. Full analysis code is in `data_pipeline.py`, `ensemble.py`, and `run_tasks.py` beside this notebook.'),
 code(SETUP+'''if RUN_TRAINING:
    from data_pipeline import prepare
    from run_tasks import task5
    task5(prepare())
R = JOEY / 'task5/results'
manifest = json.loads((R / 'data_manifest.json').read_text())
display(pd.DataFrame(manifest['split_counts']).fillna(0).astype(int))
display(Markdown(f"The early database has **{manifest['cohort_sizes']['task5']:,}** usable cases. The independent intermediate-radius cohort has **{manifest['cohort_sizes']['varied_test']:,}** usable runs across 12 radii."))
'''),
 md('## Model selection and honest error bars\n\n'+PROTOCOL+'\n\nCompare a 64–64 network with the Task 2-style 64–64–64 network and signed-asinh particle targets. Heat targets use `log1p` to retain zero values. Pilot selection uses seed 42; the final model averages seeds 42–44 after inverse transformation. The arithmetic training-mean predictor is the simple baseline.\n\nCalibrate `mean ± q × (member SD + 0.02 × training target SD)` on the separate calibration split. The conformal multiplier uses the finite-sample 90% rank. Mean-baseline intervals are independently calibrated on the same calibration cases.'),
 code("display(pd.read_csv(R / 'model_selection.csv').round(4))\ndisplay(reporting.table5().round(4))"),
 md('## Interpolation at unseen radii\n\nThe 12 nominal answers are checked against the course archive. The 1,200 varied simulations were already run and shared by Team B; 1,186 remain after the prescribed negative-heat exclusion. This workflow does not claim to have generated those simulations. None is used to tune the models.'),
 code("display(Image(filename=str(JOEY / 'task5/graphics/intermediate_parity.png')))\ndisplay(Image(filename=str(JOEY / 'task5/graphics/profile_predictions.png')))"),
 md('## Do the intervals cover TGLF?'),
 code("display(Image(filename=str(JOEY / 'task5/graphics/coverage_by_radius.png')))\ndisplay(pd.read_csv(R / 'paired_bootstrap.csv').round(4))"),
 md('## Results and limitations'),code("display(Markdown(reporting.text5()))"),
 md('The paired bootstrap resamples cases conditional on these radii; it does not establish transfer to arbitrary discharges. RMSE and MAE use original gyro-Bohm units. R² depends on the evaluation cohort’s target variance. Prediction intervals are not CGYRO uncertainty. No negative predictions are silently clipped.')])
notebooks['task6']=('01_learning_curves_and_data_coverage.ipynb',[
 md('# Task 6 · How much data and network capacity?\n\n'+CONTEXT),
 md('## Reproducible experiment\n\n'+PROTOCOL+'\n\nUse four nested training sizes (250, 1,000, 4,000, and the full training partition), three independently shuffled training draws, and hidden widths 32, 64, and 128. Each fit is a three-member ensemble. The Task 5 depth and transforms stay fixed. Early stopping uses validation; mean validation error across draws selects the width at each size. Only after all choices are frozen are the random and intermediate-radius tests scored. Training, validation and test nRMSE share the full training pool’s target standard deviation.'),
 code(SETUP+'''if RUN_TRAINING:
    from data_pipeline import prepare
    from run_tasks import task6_train, task6_score
    cohorts = prepare()
    task6_train(cohorts)
    task6_score(cohorts)
R = JOEY / 'task6/results'
display(pd.read_csv(R / 'width_selection.csv').round(4))
curves = pd.read_csv(R / 'learning_curves.csv')
choices = pd.read_csv(R / 'width_selection.csv')
selected = curves.merge(choices[['n_train','width']], on=['n_train','width'])
display(selected.groupby(['n_train','cohort','target'])[['RMSE','coverage90']].mean().round(4))
'''),
 md('## Learning curves and overfitting\n\nError bars show one standard deviation across three training draws/initializations, not confidence intervals. Training and validation errors expose overfitting; the separate test traces describe generalization after selection.'),
 code("display(Image(filename=str(JOEY / 'task6/graphics/learning_curves.png')))\ndisplay(Image(filename=str(JOEY / 'task6/graphics/network_capacity.png')))"),
 md('## Sparse training coverage versus poor prediction\n\nInput bins come from training quantiles. The support diagnostic uses distance to the fifth nearest training case in standardized model-input space; the sparsity threshold is the 90th percentile of leave-self-out training distances. Error is measured separately against held-out TGLF answers. A large distance is not proof of an inaccurate prediction, and low error does not establish dense support. Exact intermediate radii have no training cases even if nearby input values are covered.'),
 code("display(Image(filename=str(JOEY / 'task6/graphics/error_by_input.png')))\ndisplay(Image(filename=str(JOEY / 'task6/graphics/support_vs_error.png')))\ndisplay(pd.read_csv(R / 'radius_metrics.csv').round(4))"),
 md('## Are error bars useful where data are thin?'),
 code("bins = pd.read_csv(R / 'input_bins.csv')\ndisplay(bins[['feature','target','bin','n','RMSE','coverage90','mean_width','sparse_fraction']].round(4))"),
 md('## How many additional runs might help?'),code("display(Markdown(reporting.text6()))"),
 md('The handout notes roughly 5% numerical TGLF sensitivity for this plasma. That is contextual, not a proven universal noise floor or a 5% nRMSE target. The sample-scaling estimate assumes the observed validation learning-curve slope continues; it is unreliable near a plateau or when new cases cover different physics. No extra TGLF simulations were generated to verify the extrapolation.')])
notebooks['task7']=('01_second_discharge_transfer.ipynb',[
 md('# Task 7 · Transfer to a second DIII-D discharge\n\n'+CONTEXT),
 md('## Four controlled comparisons\n\n1. Freeze the original shot-128913 model from Task 6.\n2. Retrain on original plus wider five-input ranges, keeping six model features.\n3. Add q/shear-varied simulations but still expose only the original six features.\n4. Use exactly the same cases as step 3 and expose q and magnetic shear as two extra features.\n\nAll use the validation-selected Task 6 architecture and seeds 42–44. Shot 193870 is never used for model fitting, early stopping, calibration, or choosing a variant. The final comparison reports the 13 nominal profile cases separately from 517 usable varied second-discharge cases. Geometry controls use existing mentor-shared TGLF runs; we do not infer or manufacture their labels.'),
 code(SETUP+'''if RUN_TRAINING:
    from data_pipeline import load_cohorts
    from run_tasks import task7
    task7(load_cohorts())
R = JOEY / 'task7/results'
metrics = pd.read_csv(R / 'metrics.csv')
display(metrics.loc[metrics.cohort.isin(['second_profile','second_varied']),
                    ['cohort','model','target','n','MAE','RMSE','R2','coverage90','mean_width']].round(4))
'''),
 md('## Does widening the input range fix transfer?\n\nCompare original-versus-wider models, then compare six-versus-eight features on identical q/shear-varied training cases. Widening also increases sample count, so its effect cannot be attributed to range coverage alone.'),
 code("display(Image(filename=str(JOEY / 'task7/graphics/transfer_comparison.png')))\ndisplay(Image(filename=str(JOEY / 'task7/graphics/second_profile.png')))"),
 md('## Local coverage and omitted geometry\n\nAssess the second profile relative to the original profile at the same radius; global feature minima and maxima can hide local gaps. Compute shear as `Q_PRIME_LOC × (RMIN_LOC / Q_LOC)²`, matching the course templates. Radius represented geometry for the original discharge but cannot uniquely represent the changed geometry of a different discharge.'),
 code("display(pd.read_csv(R / 'profile_factor_coverage.csv').round(4))\ndisplay(Image(filename=str(JOEY / 'task7/graphics/geometry_shift.png')))"),
 md('## Did uncertainty warn of errors?\n\nRead rank correlation together with 90% coverage. A model can rank its errors reasonably while being systematically biased and under-covering the new discharge.'),
 code("display(pd.read_csv(R / 'uncertainty_warnings.csv').round(4))\ndisplay(pd.read_csv(R / 'radius_metrics.csv').round(4))"),
 md('## Results and remaining limits'),code("display(Markdown(reporting.text7()))"),
 md('Further geometry features or training cases from multiple discharges would require a new, independently held-out discharge to validate the next model. The second-discharge results shown here must not then be reused as an untouched final test.')])
for task,(name,cells) in notebooks.items():
 cells += [md('## Prediction-quality flags\n\nNegative predicted heat flux is flagged and retained in the error calculations; no predictions are silently clipped. Signed particle flux remains valid.'),
           code("quality = pd.read_csv(R / 'prediction_quality.csv')\ndisplay(quality.loc[quality.negative_heat_predictions.gt(0)].reset_index(drop=True))")]
 n=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}})
 p=JOEY/task/name;nbf.write(n,p);print(p)
