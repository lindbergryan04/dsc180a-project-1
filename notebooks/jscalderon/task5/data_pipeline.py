"""Audited course-data cohorts for Joey's Tasks 5--7; never edits source data."""
from pathlib import Path
import hashlib, json, os, sys, tarfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[3]
JOEY = REPO / 'notebooks/jscalderon'
DATA = Path(os.environ.get('DSC_DATA_DIR', REPO / 'data'))
GENERATED = DATA / 'generated/joey/tasks5_7'
sys.path.insert(0, str(REPO / 'src'))
from d3d_profile import read_values

FEATURES = ['RLTS_1','RLTS_2','RLNS_1','TAUS_2','XNUE','RMIN_LOC']
GEOMETRY_FEATURES = FEATURES + ['Q_LOC','SHEAR']
TARGETS = ['Q_i','Q_e','Gamma_e']  # same output order as Joey's Task 2
FACTORS = ['f_Te','f_Ti','f_n','f_tau','f_nu']
EXPECTED = {'team_b': '7fdca421d6a6a7103299f9d68e436f87bebed79790cc17891b7108a66ccfdd52',
            'old_b': '32be24624677181e7d41c92ee6cc9e85454a58180d09465183f81bf4118e7864'}


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False,
                              default=lambda x: x.tolist() if isinstance(x,np.ndarray) else x.item() if hasattr(x,'item') else str(x))+'\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signatures(frame):
    """Use actual inputs, including geometry, rather than contributor-local case IDs."""
    return pd.Series([hashlib.sha256(np.asarray(row,dtype='<f8').round(10).tobytes()).hexdigest()
                      for row in frame[GEOMETRY_FEATURES].to_numpy()], index=frame.index)


def normalize(frame, source):
    aliases = {f'{q}_{species}':f'{q}_{i}' for q in ['RLTS','RLNS','TAUS','MASS','ZS']
               for species,i in [('e',1),('i',2)]}
    frame=frame.rename(columns=aliases).copy()
    if 'RMIN_LOC' not in frame: frame['RMIN_LOC']=frame['r_over_a']
    if 'contributor' not in frame: frame['contributor']=frame.get('member','unknown')
    for col in GEOMETRY_FEATURES + TARGETS + ['Q_PRIME_LOC','NBASIS_MIN','NBASIS_MAX']:
        if col in frame: frame[col]=pd.to_numeric(frame[col],errors='coerce')
    frame['SHEAR']=frame['Q_PRIME_LOC']*(frame.RMIN_LOC/frame.Q_LOC)**2
    frame['source']=source
    frame['case_id']=source+':'+frame.contributor.astype(str)+':'+frame['case'].astype(str)
    frame['input_hash']=signatures(frame)
    return frame


def clean(frame, name):
    reason=pd.Series('kept',index=frame.index)
    checks=[('nonfinite',np.isfinite(frame[GEOMETRY_FEATURES+TARGETS]).all(axis=1)),
            ('invalid_input',(frame.XNUE>0)&(frame.TAUS_2>0)),
            ('negative_heat',~frame[['Q_i','Q_e']].lt(0).any(axis=1)),
            ('other_resolution',frame.NBASIS_MIN.eq(12)&frame.NBASIS_MAX.eq(12))]
    for label,ok in checks:reason.loc[reason.eq('kept')&~ok]=label
    eligible=frame.loc[reason.eq('kept')]
    duplicates=eligible.loc[eligible.input_hash.duplicated(keep=False)]
    if len(duplicates):
        for _,g in duplicates.groupby('input_hash'):
            if not np.allclose(g[TARGETS],g[TARGETS].iloc[0],rtol=1e-4,atol=1e-5):
                raise ValueError(f'{name}: identical model inputs have conflicting fluxes; audit geometry/schema')
    reason.loc[eligible.index[eligible.input_hash.duplicated()]]='duplicate_inputs'
    audit=frame[['case_id','source','RMIN_LOC']].copy();audit['reason']=reason
    audit.to_csv(JOEY/'task5/results'/f'quality_{name}.csv',index=False)
    result=frame.loc[reason.eq('kept')].sort_values('input_hash').reset_index(drop=True)
    return result,reason.value_counts().to_dict()


def split(frame, inherited=None, seed=42):
    """60/15/10/15 train/tuning/calibration/test, stratified by radius.

    Larger releases inherit earlier membership by input hash, including all held-out rows.
    """
    f=frame.copy();f['split']=f.input_hash.map(inherited or {}).astype('object')
    new=f.index[f['split'].isna()].to_numpy()
    if len(new):
        train,hold=train_test_split(new,test_size=.40,random_state=seed,stratify=f.loc[new,'RMIN_LOC'])
        tune,rest=train_test_split(hold,test_size=.625,random_state=seed+1,stratify=f.loc[hold,'RMIN_LOC'])
        calib,test=train_test_split(rest,test_size=.60,random_state=seed+2,stratify=f.loc[rest,'RMIN_LOC'])
        for name,ids in [('train',train),('validation',tune),('calibration',calib),('test',test)]:f.loc[ids,'split']=name
    assert f.input_hash.is_unique and f['split'].notna().all()
    return f


def archived_profile(path):
    """Parse supplied input decks using the shared parser and the mentor answer table."""
    rows={};answers={}
    with tarfile.open(path) as a:
        for m in a:
            if not m.isfile():continue
            if m.name.endswith('/input.tglf'):
                key=m.name.split('/')[-3];rows[key]=read_values(a.extractfile(m).read().decode())
            elif m.name.endswith('answers.dat'):
                for line in a.extractfile(m).read().decode().splitlines():
                    v=line.split()
                    if len(v)==5 and v[0].startswith('r'):
                        answers[v[0]]=dict(zip(['RMIN_LOC','Q_e','Q_i','Gamma_e'],map(float,v[1:])))
    for key,row in rows.items():
        row.update(answers.get(key,{}));row['case']=key;row['contributor']='mentor'
    return pd.DataFrame(rows.values())


def prepare():
    for task in ['task5','task6','task7']:(JOEY/task/'results').mkdir(parents=True,exist_ok=True)
    GENERATED.mkdir(parents=True,exist_ok=True)
    paths={'team_a':REPO/'notebooks/ryan/task4/d3d_team_database.csv',
           'old_b':REPO/'notebooks/sbhatnagar/task5/data/team_b_d3d_database.csv',
           'team_b':DATA/'Task6_DIIID_Surrogate/team_b_d3d_database.csv',
           'profile_test':DATA/'Task5_DIIID_Surrogate/d3d_profile_test.tar.gz',
           'profile_second':DATA/'Task7_Second_Discharge/d3d_profile_193870.tar.gz'}
    for name,expected in EXPECTED.items():
        if digest(paths[name])!=expected:raise ValueError(f'{name}: source revision differs; audit before rerunning')
    a=normalize(pd.read_csv(paths['team_a']), 'team_a')
    old=normalize(pd.read_csv(paths['old_b']), 'team_b_early')
    b=normalize(pd.read_csv(paths['team_b'],low_memory=False),'team_b_late')
    assert len(b)==75928
    # Confirm the shared Team A table contains Joey's seed-3 Task 4 contribution.
    mine=pd.read_csv(JOEY/'task4/d3d_database.csv');own=a.loc[a.seed.eq(3)]
    assert len(mine)==len(own)==1000
    check=mine.merge(own,on='case',suffixes=('_own','_team'),validate='one_to_one')
    for col in FEATURES[:-1]+TARGETS:
        assert np.allclose(check[col+'_own'],check[col+'_team'],rtol=1e-5,atol=1e-6),col
    first,audit5=clean(pd.concat([a,old],ignore_index=True),'task5')
    first=split(first)
    # Keep old data first so deduplication preserves their recorded identities.
    standard=b.loc[b['set'].eq('task4')&b.discharge.eq(128913)&b.isotope.eq('D')]
    full,audit6=clean(pd.concat([a,old,standard],ignore_index=True),'task6')
    full=split(full,dict(zip(first.input_hash,first['split'])))
    common=first[['input_hash','split']].merge(full[['input_hash','split']],on='input_hash',suffixes=('_5','_6'))
    assert len(common)==len(first) and (common.split_5==common.split_6).all()
    # Geometry is fixed at each original radius; radius is valid only in this one-shot task.
    for col in ['Q_LOC','SHEAR','KAPPA_LOC','DRMAJDX_LOC']:
        assert full.groupby('RMIN_LOC')[col].nunique().max()==1,(col,'not fixed by radius')
    cohorts={'task5':first,'task6':full}
    for label,key in [('varied_test','test_varied'),('wide','wide'),('wide_qs','wide_qs'),('second_varied','second_varied'),('second_profile','second')]:
        raw=b.loc[b['set'].eq(key)].copy()
        c,audit=clean(raw,label)
        cohorts[label]=c
    nominal=b.loc[b['set'].eq('answers_check')].copy()
    cohorts['nominal']=nominal
    profile=normalize(archived_profile(paths['profile_test']),'mentor_intermediate')
    assert len(profile)==12
    cohorts['intermediate_profile']=profile
    # Verify these supplied targets against the independent course answer archive.
    shared=profile.merge(nominal,on='RMIN_LOC',suffixes=('_archive','_db'),validate='one_to_one')
    for t in TARGETS:assert np.allclose(shared[t+'_archive'],shared[t+'_db'],rtol=1e-4,atol=1e-5)
    second_decks=archived_profile(paths['profile_second'])
    second=cohorts['second_profile']
    assert len(second)==len(second_decks)==13
    for c in FEATURES+['Q_LOC','Q_PRIME_LOC']:
        assert np.allclose(second.sort_values('RMIN_LOC')[c],second_decks.sort_values('RMIN_LOC')[c],rtol=1e-4,atol=1e-6),c
    # Test cohorts are never included in training or calibration, even via copied cases.
    used=set(full.input_hash)
    for key in ['varied_test','intermediate_profile','second_varied','second_profile']:
        assert not used.intersection(cohorts[key].input_hash),key
    original_radius=set(full.RMIN_LOC.round(6))
    assert not original_radius.intersection(cohorts['varied_test'].RMIN_LOC.round(6))
    assert cohorts['varied_test'].groupby('RMIN_LOC').size().min()>=20
    for key in ['wide','wide_qs']:
        c=cohorts[key]
        assert not used.intersection(c.input_hash)
        cohorts[key]=split(c,seed=142 if key=='wide' else 242)
    for key,c in cohorts.items():c.to_csv(GENERATED/f'{key}.csv',index=False)
    for key,task in [('task5','task5'),('task6','task6'),('wide','task7'),('wide_qs','task7')]:
        cohorts[key][['case_id','input_hash','RMIN_LOC','split']].to_csv(JOEY/task/'results'/f'split_{key}.csv',index=False)
    manifest={'sources':{k:{'path':os.path.relpath(p,REPO),'sha256':digest(p)} for k,p in paths.items()},
              'cohort_sizes':{k:len(v) for k,v in cohorts.items()},'task5_quality':audit5,'task6_quality':audit6,
              'split_counts':{k:cohorts[k]['split'].value_counts().to_dict() for k in ['task5','task6','wide','wide_qs']},
              'zero_heat_cases':int((full[['Q_i','Q_e']]==0).any(axis=1).sum()),
              'negative_particle_cases_retained':int((full.Gamma_e<0).sum()),
              'varied_test_source':'Existing Team B TGLF simulations at 12 intermediate radii; no new TGLF calls by this workflow.',
              'context':'Joey Task 4 seed 3 verified against team table; independent Tasks 5--7 splits, not Ryan model results.'}
    write_json(JOEY/'task5/results/data_manifest.json',manifest)
    print(json.dumps(manifest['cohort_sizes']),flush=True)
    return cohorts


def load_cohorts():
    return {p.stem:pd.read_csv(p,low_memory=False) for p in GENERATED.glob('*.csv')}


if __name__=='__main__':prepare()
