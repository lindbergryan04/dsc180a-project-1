"""Compare training support with errors, without fitting or selecting another model.

Run after task6-score. The model, intermediate-radius forecasts and neighbor flags
are frozen Task 6 outputs. Large-error cutoffs use validation labels only.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent/'task5'))
from data_pipeline import GENERATED,FEATURES,TARGETS,load_cohorts,write_json,digest
from ensemble import predict,x_values


def analyze():
    run=json.loads((CODE/'results/final_model.json').read_text())['run']
    checkpoint=GENERATED/'task6'/run/'model.joblib'
    model=joblib.load(checkpoint);data=load_cohorts()['task6']
    train=data.loc[data['split'].eq('train')];val=data.loc[data['split'].eq('validation')]
    z=model['members'][0]['xs'].transform(x_values(train,FEATURES))
    nn=NearestNeighbors(n_neighbors=6).fit(z)
    distances=nn.kneighbors(z)[0][:,-1]  # self is first, leaving five other cases
    sparse_cut=float(np.quantile(distances,.9))
    val_prediction,_=predict(model,val)
    cut=np.quantile(np.abs(val_prediction-val[TARGETS].to_numpy()),.9,axis=0)
    all_predictions=pd.read_csv(GENERATED/'task6_predictions.csv.gz',float_precision='round_trip')
    f=all_predictions.loc[all_predictions.run.eq(run)&all_predictions.cohort.eq('intermediate_varied')].copy()
    support=pd.read_csv(CODE/'results/support_diagnostics.csv',float_precision='round_trip')
    assert support.input_hash.is_unique
    f=f.merge(support[['input_hash','neighbor_distance','sparse']],on='input_hash',validate='many_to_one')
    assert np.array_equal(f['sparse'],f.neighbor_distance>sparse_cut)
    f['absolute_error']=np.abs(f.prediction-f.truth)
    f['training_target_sd']=f.target.map(dict(zip(TARGETS,model['train_scale'])))
    f['normalized_absolute_error']=f.absolute_error/f.training_target_sd
    f['large_error_cutoff']=f.target.map(dict(zip(TARGETS,cut)))
    f['large_error']=f.absolute_error>f.large_error_cutoff
    f['normalized_large_error_cutoff']=f.large_error_cutoff/f.training_target_sd
    f['sparse_distance_cutoff']=sparse_cut
    f['category']=np.select([f['sparse']&f.large_error,f['sparse']&~f.large_error,
                             ~f['sparse']&f.large_error],['sparse_large_error','sparse_other_error','supported_large_error'],
                            default='supported_other_error')
    cols=['case_id','input_hash','RMIN_LOC','target','neighbor_distance','sparse_distance_cutoff','sparse',
          'absolute_error','training_target_sd','normalized_absolute_error','large_error_cutoff',
          'normalized_large_error_cutoff','large_error','category']
    f[cols].to_csv(CODE/'results/support_error_cases.csv',index=False)
    rows=[]
    for target,g in f.groupby('target',sort=False):
        sparse=g['sparse'];large=g.large_error
        row={'target':target,'n':len(g),'sparse_n':int(sparse.sum()),'large_error_n':int(large.sum()),
             'sparse_large_error_n':int((sparse&large).sum()),'sparse_other_error_n':int((sparse&~large).sum()),
             'supported_large_error_n':int((~sparse&large).sum()),'supported_other_error_n':int((~sparse&~large).sum()),
             'large_errors_flagged_sparse_fraction':float((sparse&large).sum()/large.sum()),
             'sparse_cases_with_large_error_fraction':float((sparse&large).sum()/sparse.sum()),
             'neighbor_error_spearman':float(spearmanr(g.neighbor_distance,g.absolute_error).statistic),
             'large_error_cutoff':float(g.large_error_cutoff.iloc[0]),
             'normalized_large_error_cutoff':float(g.normalized_large_error_cutoff.iloc[0]),
             'sparse_mean_normalized_absolute_error':float(g.loc[sparse,'normalized_absolute_error'].mean()),
             'supported_mean_normalized_absolute_error':float(g.loc[~sparse,'normalized_absolute_error'].mean())}
        assert sum(row[c] for c in ['sparse_large_error_n','sparse_other_error_n','supported_large_error_n','supported_other_error_n'])==len(g)
        rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(CODE/'results/support_error_summary.csv',index=False)
    method={'model_run':run,'training_cases':len(train),'validation_cases':len(val),'evaluation_cases':len(support),
            'features':FEATURES,'input_transform':'log10(XNUE), then StandardScaler fitted on training only',
            'neighbors':5,'training_distance':'Fifth other neighbor, excluding self',
            'sparse_threshold_quantile':.9,'sparse_distance_cutoff':sparse_cut,
            'large_error_cutoff_quantile':.9,'large_error_cutoff_source':'validation absolute errors, separately per flux',
            'purpose':'Descriptive post hoc diagnostic of a frozen model, not a prospectively validated data-acquisition rule',
            'source_sha256':{'checkpoint':digest(checkpoint),'support_csv':digest(CODE/'results/support_diagnostics.csv'),
                             'forecasts':digest(GENERATED/'task6_predictions.csv.gz')},
            'code_sha256':digest(Path(__file__))}
    write_json(CODE/'results/support_error_method.json',method)
    print(summary.to_string(index=False))
    return summary


if __name__=='__main__':analyze()
