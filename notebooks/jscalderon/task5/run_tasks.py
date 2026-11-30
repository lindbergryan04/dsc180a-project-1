"""Run Joey's Tasks 5--7. Actual model fits live under ignored data/generated/."""
from pathlib import Path
from dataclasses import replace, asdict
import argparse, json, platform, time
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr
from data_pipeline import (REPO,JOEY,GENERATED,FEATURES,GEOMETRY_FEATURES,TARGETS,FACTORS,
                           prepare,load_cohorts,write_json,split)
from ensemble import Config,fit,predict,calibrate,forecast as _forecast,metrics,val_score,x_values


def forecast(*args,**kwargs):
    # Preserve exact float32 model values when CSV writes them as float64 decimals.
    # Otherwise pandas' short float32 representation loses precision on float64 readback.
    f=_forecast(*args,**kwargs)
    for col in ['truth','prediction','lower','upper','member_sd']:f[col]=f[col].astype(np.float64)
    return f


def part(frame,name):return frame.loc[frame['split'].eq(name)].reset_index(drop=True)
def directory(task):return JOEY/task/'results'
def save(frame,task,name):frame.to_csv(directory(task)/name,index=False)
def save_prediction_quality(pred,task):
    groups=['cohort','model','target']+(['run'] if 'run' in pred else [])
    rows=[]
    for key,g in pred.groupby(groups):
        target=key[2]
        rows.append({**dict(zip(groups,key)),'n':len(g),
            'negative_heat_predictions':int((g.prediction<0).sum()) if target!='Gamma_e' else 0,
            'negative_truth_cases':int((g.truth<0).sum()),
            'flux_sign_matches':int((np.sign(g.truth)==np.sign(g.prediction)).sum()),
            'nonfinite_predictions':int((~np.isfinite(g.prediction)).sum())})
    save(pd.DataFrame(rows),task,'prediction_quality.csv')
def save_predictions(pred,task):
    pred.to_csv(GENERATED/f'{task}_predictions.csv.gz',index=False,compression='gzip')
    save(metrics(pred,('cohort','model','target')),task,'metrics.csv')
    save_prediction_quality(pred,task)


def task5(cohorts):
    f=cohorts['task5'];train=part(f,'train');val=part(f,'validation');cal=part(f,'calibration')
    configs=[Config(widths=(64,64)),Config(),Config(mode='asinh')]
    pilots=[]
    for i,cfg in enumerate(configs):
        obj=fit(replace(cfg,seeds=(42,)),train,val,FEATURES,GENERATED/f'task5/pilot_{i}')
        score=val_score(obj,val);pilots.append({'candidate':i,'widths':'-'.join(map(str,cfg.widths)),'mode':cfg.mode,'validation_nRMSE':score})
        print('Task5 pilot',pilots[-1],flush=True)
    best=min(pilots,key=lambda a:a['validation_nRMSE'])['candidate'];cfg=configs[best]
    save(pd.DataFrame(pilots),'task5','model_selection.csv')
    write_json(directory('task5')/'selection.json',{'config':asdict(cfg),'selection_split':'validation',
        'test_used_for_selection':False,'features':FEATURES,'winner':best})
    obj=fit(cfg,train,val,FEATURES,GENERATED/'task5/final');interval=calibrate(obj,cal)
    write_json(directory('task5')/'calibration.json',interval)
    pred=[]
    for label,g in [('validation',val),('test',part(f,'test')),('intermediate_profile',cohorts['intermediate_profile']),('intermediate_varied',cohorts['varied_test'])]:
        for model in ['ensemble','mean_baseline']:
            q=forecast(obj,g,interval,model);q['cohort']=label;pred.append(q)
    pred=pd.concat(pred,ignore_index=True);save_predictions(pred,'task5')
    save(pred.loc[pred.cohort.eq('intermediate_profile')],'task5','profile_predictions.csv')
    save(metrics(pred.loc[pred.cohort.eq('intermediate_varied')],('RMIN_LOC','model','target')),'task5','radius_metrics.csv')
    # Paired bootstrap: resample cases, keeping all flux predictions paired per draw.
    rng=np.random.default_rng(42);rows=[]
    for target in TARGETS:
        g=pred.loc[pred.cohort.eq('intermediate_varied')&pred.target.eq(target)]
        a=g.loc[g.model.eq('ensemble')].set_index('input_hash');b=g.loc[g.model.eq('mean_baseline')].set_index('input_hash').loc[a.index]
        ae=a.prediction.to_numpy()-a.truth.to_numpy();be=b.prediction.to_numpy()-b.truth.to_numpy()
        diffs=[]
        for _ in range(2000):
            idx=rng.integers(0,len(a),len(a));diffs.append(np.sqrt(np.mean(ae[idx]**2))-np.sqrt(np.mean(be[idx]**2)))
        rows.append({'target':target,'RMSE_difference_ensemble_minus_baseline':np.sqrt(np.mean(ae**2))-np.sqrt(np.mean(be**2)),
                     'ci95_lower':np.quantile(diffs,.025),'ci95_upper':np.quantile(diffs,.975),'bootstrap_unit':'case, conditional on supplied radii','draws':2000})
    save(pd.DataFrame(rows),'task5','paired_bootstrap.csv')
    print('Task5 finished',flush=True)


def task6_train(cohorts):
    f=cohorts['task6'];train=part(f,'train');val=part(f,'validation')
    common_scale=np.maximum(train[TARGETS].std(ddof=0).to_numpy(),1e-8)
    cfg=Config(**{**json.loads((directory('task5')/'selection.json').read_text())['config']})
    cfg=replace(cfg,widths=tuple(cfg.widths),seeds=tuple(cfg.seeds))
    sizes=[250,1000,4000,len(train)];runs=[]
    for draw in range(3):
        order=np.random.default_rng(142+draw).permutation(len(train))
        for n in sizes:
            subset=train.iloc[order[:n]].sort_values('input_hash').reset_index(drop=True)
            for width in [32,64,128]:
                c=replace(cfg,widths=(width,)*len(cfg.widths),seeds=tuple(42+draw*10+i for i in range(3)))
                run=f'n{n}_draw{draw}_w{width}'
                start=time.perf_counter();obj=fit(c,subset,val,FEATURES,GENERATED/'task6'/run)
                pv,_=predict(obj,val)
                rec={'run':run,'n_train':n,'draw':draw,'width':width,
                    'validation_nRMSE':float(np.mean(np.sqrt(np.mean((pv-val[TARGETS].to_numpy())**2,axis=0))/common_scale)),
                    'parameters_per_member':obj['members'][0]['parameters'],'mean_best_epoch':np.mean([m['best_epoch'] for m in obj['members']]),
                    'fit_seconds':sum(m['seconds'] for m in obj['members'])}
                p,_=predict(obj,subset);rec['train_nRMSE']=np.mean(np.sqrt(np.mean((p-subset[TARGETS].to_numpy())**2,axis=0))/common_scale)
                for j,t in enumerate(TARGETS):
                    rec['train_RMSE_'+t]=float(np.sqrt(np.mean((p[:,j]-subset[t].to_numpy())**2)))
                    rec['validation_RMSE_'+t]=float(np.sqrt(np.mean((pv[:,j]-val[t].to_numpy())**2)))
                runs.append(rec);save(pd.DataFrame(runs),'task6','training_runs.csv')
                print('Task6',run,'val',round(rec['validation_nRMSE'],4),'seconds',round(time.perf_counter()-start,1),flush=True)
    runs=pd.DataFrame(runs);averages=runs.groupby(['n_train','width']).validation_nRMSE.mean().reset_index()
    choices=averages.loc[averages.groupby('n_train').validation_nRMSE.idxmin()].sort_values('n_train')
    save(choices,'task6','width_selection.csv')
    write_json(directory('task6')/'selection.json',{'selected_widths':dict(zip(choices.n_train.astype(str),choices.width.astype(int))),
        'base_config':asdict(cfg),'selection_split':'validation','test_used_for_selection':False,'draws':3,'members_per_ensemble':3})
    print('Task6 selections frozen',choices.to_dict('records'),flush=True)


def task6_score(cohorts):
    import joblib
    f=cohorts['task6'];cal=part(f,'calibration');test=part(f,'test');train=part(f,'train')
    common_scale=np.maximum(train[TARGETS].std(ddof=0).to_numpy(),1e-8)
    rows=[];pred=[];baseline_rows=[]
    for r in pd.read_csv(directory('task6')/'training_runs.csv').to_dict('records'):
        obj=joblib.load(GENERATED/'task6'/r['run']/'model.joblib');inter=calibrate(obj,cal)
        for label,g in [('test',test),('intermediate_varied',cohorts['varied_test'])]:
            q=forecast(obj,g,inter);q['cohort']=label;q['run']=r['run'];q['n_train']=r['n_train'];q['width']=r['width'];q['draw']=r['draw'];pred.append(q)
            m=metrics(q);m['cohort']=label
            for key in ['run','n_train','width','draw','train_nRMSE','validation_nRMSE','mean_best_epoch','parameters_per_member']:m[key]=r[key]
            m['nRMSE']=m.apply(lambda a:a.RMSE/common_scale[TARGETS.index(a.target)],axis=1);rows.append(m)
            bm=metrics(forecast(obj,g,inter,'mean_baseline'));bm['cohort']=label
            for key in ['run','n_train','width','draw']:bm[key]=r[key]
            baseline_rows.append(bm)
    allm=pd.concat(rows,ignore_index=True);save(allm,'task6','learning_curves.csv')
    save(pd.concat(baseline_rows,ignore_index=True),'task6','baseline_learning_curves.csv')
    allpred=pd.concat(pred,ignore_index=True);allpred.to_csv(GENERATED/'task6_predictions.csv.gz',index=False,compression='gzip')
    save_prediction_quality(allpred,'task6')
    choices=pd.read_csv(directory('task6')/'width_selection.csv');n=len(train);width=int(choices.loc[choices.n_train.eq(n),'width'].iloc[0])
    obj=joblib.load(GENERATED/'task6'/f'n{n}_draw0_w{width}'/'model.joblib');inter=calibrate(obj,cal)
    # Baseline trained on the same full-size training pool.
    base=[]
    for label,g in [('test',test),('intermediate_varied',cohorts['varied_test'])]:
        q=forecast(obj,g,inter,'mean_baseline');q['cohort']=label;base.append(q)
    save(metrics(pd.concat(base),('cohort','model','target')),'task6','baseline_metrics.csv')
    diagnostics=forecast(obj,cohorts['varied_test'],inter)
    save(metrics(diagnostics,('RMIN_LOC','model','target')),'task6','radius_metrics.csv')
    # Local, train-defined bins; distinguish support from measured error.
    nn=NearestNeighbors(n_neighbors=5).fit(obj['members'][0]['xs'].transform(x_values(train,FEATURES)))
    nn_train=nn.kneighbors(obj['members'][0]['xs'].transform(x_values(train,FEATURES)),n_neighbors=6)[0][:,-1]
    evalf=cohorts['varied_test'];dist=nn.kneighbors(obj['members'][0]['xs'].transform(x_values(evalf,FEATURES)))[0][:,-1]
    threshold=float(np.quantile(nn_train,.9));support=evalf[['case_id','input_hash','RMIN_LOC']].copy();support['neighbor_distance']=dist;support['sparse']=dist>threshold
    support.to_csv(directory('task6')/'support_diagnostics.csv',index=False)
    records=[]
    for feature in FEATURES:
        edges=np.unique(np.quantile(train[feature],[0,.2,.4,.6,.8,1]));labels=np.digitize(evalf[feature],edges[1:-1])
        for b in range(len(edges)-1):
            ids=evalf.loc[labels==b,'input_hash'];g=diagnostics.loc[diagnostics.input_hash.isin(ids)]
            for rec in metrics(g).to_dict('records'):
                rec.update(feature=feature,bin=b,lower=float(edges[b]),upper=float(edges[b+1]),
                    training_count=int(((train[feature]>=edges[b])&(train[feature]<=edges[b+1])).sum()),
                    sparse_fraction=float(np.mean(dist[labels==b]>threshold)))
                records.append(rec)
    save(pd.DataFrame(records),'task6','input_bins.csv')
    # Estimate sample scaling from selected widths and validation only, not test-guided model choice.
    estimates=[]
    for target in TARGETS:
        j=TARGETS.index(target);errors=[]
        for size in choices.n_train:
            w=int(choices.loc[choices.n_train.eq(size),'width'].iloc[0]);ev=[]
            for draw in range(3):
                model=joblib.load(GENERATED/'task6'/f'n{size}_draw{draw}_w{w}'/'model.joblib');p,_=predict(model,part(f,'validation'))
                ev.append(np.sqrt(np.mean((p[:,j]-part(f,'validation')[target].to_numpy())**2)))
            errors.append(np.mean(ev))
        slope,intercept=np.polyfit(np.log(choices.n_train.to_numpy()[-3:]),np.log(errors[-3:]),1)
        multiplier=float(2**(-1/slope)) if slope<0 else None
        estimates.append({'target':target,'validation_power_slope':float(slope),'training_multiplier_to_halve_error':multiplier,
                          'caution':'Rough extrapolation of last three validation sizes; no guaranteed power law or achievable error floor.'})
    write_json(directory('task6')/'sample_scaling.json',estimates)
    write_json(directory('task6')/'final_model.json',{'run':f'n{n}_draw0_w{width}','width':width,'selection':'width averaged across validation draws; draw 0 fixed in advance'})
    print('Task6 finished',flush=True)


def task7(cohorts):
    import joblib
    f=cohorts['task6'];basecfg=json.loads((directory('task6')/'selection.json').read_text())['base_config']
    cfg=Config(**basecfg);cfg=replace(cfg,widths=tuple(cfg.widths),seeds=(42,43,44))
    selected=json.loads((directory('task6')/'final_model.json').read_text());cfg=replace(cfg,widths=(selected['width'],)*len(cfg.widths))
    wide=cohorts['wide'];qs=cohorts['wide_qs']
    models={};configs=[]
    base=joblib.load(GENERATED/'task6'/selected['run']/'model.joblib')
    models['original_6_features']=(base,calibrate(base,part(f,'calibration')))
    experiments=[('wider_6_features',[f,wide],FEATURES),('wider_qs_6_features',[f,wide,qs],FEATURES),
                 ('wider_qs_8_features',[f,wide,qs],GEOMETRY_FEATURES)]
    for name,frames,features in experiments:
        data=pd.concat(frames,ignore_index=True);assert data.input_hash.is_unique
        train=part(data,'train');val=part(data,'validation');cal=part(data,'calibration')
        model=fit(cfg,train,val,features,GENERATED/'task7'/name);models[name]=(model,calibrate(model,cal))
        configs.append({'model':name,'n_train':len(train),'n_validation':len(val),'n_calibration':len(cal),
                        'features':features,'validation_nRMSE':val_score(model,val)})
        print('Task7 trained',name,'val',configs[-1]['validation_nRMSE'],flush=True)
    write_json(directory('task7')/'selection.json',{'config':asdict(cfg),'experiments':configs,
        'second_discharge_used_for_training_or_selection':False,'note':'Same architecture and seeds across widening/feature controls; no tuning on second discharge.'})
    # All models now frozen. Score unchanged on shot 193870.
    pred=[]
    for name,(model,inter) in models.items():
        for cohort,g in [('original_test',part(f,'test')),('intermediate_varied',cohorts['varied_test']),
                         ('second_profile',cohorts['second_profile']),('second_varied',cohorts['second_varied'])]:
            q=forecast(model,g,inter);q['model']=name;q['cohort']=cohort;pred.append(q)
    original,original_inter=models['original_6_features']
    for cohort,g in [('original_test',part(f,'test')),('intermediate_varied',cohorts['varied_test']),
                     ('second_profile',cohorts['second_profile']),('second_varied',cohorts['second_varied'])]:
        q=forecast(original,g,original_inter,'mean_baseline');q['cohort']=cohort;pred.append(q)
    pred=pd.concat(pred,ignore_index=True);save_predictions(pred,'task7')
    save(pred.loc[pred.cohort.eq('second_profile')],'task7','profile_predictions.csv')
    save(metrics(pred.loc[pred.cohort.eq('second_varied')],('RMIN_LOC','model','target')),'task7','radius_metrics.csv')
    # Training-only feature bounds and distances, evaluated separately from observed errors.
    support=[];warning=[]
    for name,(model,inter) in models.items():
        if name=='original_6_features':tr=part(f,'train')
        else:tr=pd.concat([part(g,'train') for g in ([f,wide] if name=='wider_6_features' else [f,wide,qs])])
        g=cohorts['second_profile'];features=model['features']
        for feat in features:
            lo,hi=tr[feat].min(),tr[feat].max()
            for _,r in g.iterrows():support.append({'model':name,'case_id':r.case_id,'RMIN_LOC':r.RMIN_LOC,'feature':feat,
                    'value':r[feat],'train_min':lo,'train_max':hi,'outside':bool(r[feat]<lo or r[feat]>hi)})
        p=pred.loc[pred.model.eq(name)&pred.cohort.eq('second_varied')]
        for target,z in p.groupby('target'):
            corr,pvalue=spearmanr((z.upper-z.lower)/2,np.abs(z.prediction-z.truth))
            warning.append({'model':name,'target':target,'uncertainty_error_spearman':corr,'p_value':pvalue,
                'coverage90':((z.truth>=z.lower)&(z.truth<=z.upper)).mean()})
    save(pd.DataFrame(support),'task7','input_coverage.csv');save(pd.DataFrame(warning),'task7','uncertainty_warnings.csv')
    # Radius-conditional factors avoid mistaking global range overlap for local coverage.
    reference=cohorts['nominal'].set_index('RMIN_LOC')
    bounds={'RLTS_1':(.6,1.4),'RLTS_2':(.6,1.4),'RLNS_1':(.6,1.4),
            'TAUS_2':(.75,1.25),'XNUE':(.5,2.)}
    factor_rows=[]
    for _,row in cohorts['second_profile'].iterrows():
        for feature,(lo,hi) in bounds.items():
            factor=float(row[feature]/reference.loc[row.RMIN_LOC,feature])
            factor_rows.append({'RMIN_LOC':row.RMIN_LOC,'feature':feature,'factor_vs_original_profile':factor,
                                'original_lower_factor':lo,'original_upper_factor':hi,'outside_local_range':factor<lo or factor>hi})
    save(pd.DataFrame(factor_rows),'task7','profile_factor_coverage.csv')
    # Quantify unmodeled geometry shift; q/shear cannot stand in for all geometry.
    original=cohorts['nominal'].loc[cohorts['nominal'].RMIN_LOC.isin(np.arange(20,81,5)/100)]
    second=cohorts['second_profile'];rows=[]
    for feat in ['Q_LOC','SHEAR','KAPPA_LOC','DELTA_LOC','DRMAJDX_LOC','RMAJ_LOC']:
        j=original[['RMIN_LOC',feat]].merge(second[['RMIN_LOC',feat]],on='RMIN_LOC',suffixes=('_original','_second'))
        for _,r in j.iterrows():rows.append({'RMIN_LOC':r.RMIN_LOC,'feature':feat,'original':r[feat+'_original'],'second':r[feat+'_second']})
    save(pd.DataFrame(rows),'task7','geometry_shift.csv')
    print('Task7 finished',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','task5','task6-train','task6-score','task7','all']);args=parser.parse_args()
    if args.stage in ['prepare','all']:cohorts=prepare()
    else:cohorts=load_cohorts()
    if args.stage in ['task5','all']:task5(cohorts)
    if args.stage in ['task6-train','all']:task6_train(cohorts)
    if args.stage in ['task6-score','all']:task6_score(cohorts)
    if args.stage in ['task7','all']:task7(cohorts)

if __name__=='__main__':main()
