"""Figures and data-derived notebook commentary for Joey's executed experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_pipeline import JOEY,GENERATED,TARGETS,FEATURES

LABELS={'Q_i':'Ion heat flux','Q_e':'Electron heat flux','Gamma_e':'Electron particle flux'}
COLORS=['#31688e','#35b779','#e17c05','#8e5ea2']
plt.rcParams.update({'figure.dpi':110,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})

def read(task,name):return pd.read_csv(JOEY/task/'results'/name)
def figure(task,name,fig):
    p=JOEY/task/'graphics'/name;p.parent.mkdir(exist_ok=True);fig.tight_layout();fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig);return p


def task5_figures():
    pred=pd.read_csv(GENERATED/'task5_predictions.csv.gz');g=pred.loc[pred.model.eq('ensemble')&pred.cohort.eq('intermediate_varied')]
    fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    for ax,t in zip(axes,TARGETS):
        z=g.loc[g.target.eq(t)];ax.scatter(z.truth,z.prediction,s=8,alpha=.45,c=z.RMIN_LOC,cmap='viridis')
        low=min(z.truth.min(),z.prediction.min());high=max(z.truth.max(),z.prediction.max());ax.plot([low,high],[low,high],color='black',lw=1)
        ax.set(title=LABELS[t],xlabel='Numerical TGLF',ylabel='Ensemble prediction');ax.set_xscale('symlog',linthresh=1);ax.set_yscale('symlog',linthresh=1)
    fig.suptitle('Task 5: transfer to 12 unseen radii (1,186 varied cases)',y=1.04);figure('task5','intermediate_parity.png',fig)
    p=read('task5','profile_predictions.csv');fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    for ax,t in zip(axes,TARGETS):
        z=p.loc[p.model.eq('ensemble')&p.target.eq(t)].sort_values('RMIN_LOC');r=z.RMIN_LOC.to_numpy()
        ax.fill_between(r,z.lower,z.upper,color=COLORS[0],alpha=.2,label='90% interval');ax.plot(r,z.prediction,'o-',c=COLORS[0],label='Ensemble');ax.plot(r,z.truth,'k.--',label='TGLF')
        ax.set(title=LABELS[t],xlabel='r/a',ylabel='Gyro-Bohm flux')
    axes[0].legend(fontsize=8);figure('task5','profile_predictions.png',fig)
    m=read('task5','radius_metrics.csv');fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    for ax,t in zip(axes,TARGETS):
        for model,color in [('ensemble',COLORS[0]),('mean_baseline','#888888')]:
            z=m.loc[m.target.eq(t)&m.model.eq(model)].sort_values('RMIN_LOC');ax.plot(z.RMIN_LOC,z.coverage90,'o-',c=color,label=model)
        ax.axhline(.9,c='black',ls='--',lw=1);ax.set(title=LABELS[t],ylim=(0,1.03),xlabel='r/a',ylabel='90% interval coverage')
    axes[0].legend(fontsize=8);figure('task5','coverage_by_radius.png',fig)


def task6_figures():
    runs=read('task6','training_runs.csv');curves=read('task6','learning_curves.csv');choice=read('task6','width_selection.csv')
    chosen=curves.merge(choice[['n_train','width']],on=['n_train','width'])
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,t in zip(axes,TARGETS):
        baseline=read('task6','baseline_learning_curves.csv').merge(choice[['n_train','width']],on=['n_train','width'])
        v=baseline.loc[baseline.target.eq(t)&baseline.cohort.eq('test')].groupby('n_train').RMSE.mean()
        ax.plot(v.index,v.values,'--',c='#777777',label='Mean baseline (test)',lw=1)
        for label,color in [('train',COLORS[1]),('validation',COLORS[2])]:
            z=runs.merge(choice[['n_train','width']],on=['n_train','width']);v=z.groupby('n_train')['%s_RMSE_%s'%(label,t)].agg(['mean','std'])
            ax.errorbar(v.index,v['mean'],yerr=v['std'],fmt='o-',c=color,label=label,capsize=3)
        for label,color in [('test',COLORS[0]),('intermediate_varied',COLORS[3])]:
            v=chosen.loc[chosen.target.eq(t)&chosen.cohort.eq(label)].groupby('n_train').RMSE.agg(['mean','std'])
            ax.errorbar(v.index,v['mean'],yerr=v['std'],fmt='o-',c=color,label=label,capsize=3)
        ax.set(title=LABELS[t],xscale='log',yscale='log',xlabel='Training cases',ylabel='RMSE (gyro-Bohm)')
    axes[0].legend(fontsize=7);fig.suptitle('Task 6: widths chosen on validation; bands show three training draws',y=1.04);figure('task6','learning_curves.png',fig)
    fig,ax=plt.subplots(figsize=(7.5,4))
    for i,n in enumerate(sorted(runs.n_train.unique())):
        z=runs.loc[runs.n_train.eq(n)].groupby('width').validation_nRMSE.agg(['mean','std']);ax.errorbar(z.index,z['mean'],yerr=z['std'],fmt='o-',label=f'{n:,} cases',capsize=4,c=COLORS[i])
    ax.set(xlabel='Units per hidden layer',ylabel='Mean validation nRMSE',title='Capacity comparison (3 ensemble repeats)');ax.legend();figure('task6','network_capacity.png',fig)
    inp=read('task6','input_bins.csv');full=pd.read_csv(GENERATED/'task6.csv');scale=full.loc[full['split'].eq('train'),TARGETS].std(ddof=0)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,feature in zip(axes.flat,FEATURES):
        for t,col in zip(TARGETS,COLORS):
            z=inp.loc[inp.feature.eq(feature)&inp.target.eq(t)].sort_values('bin');ax.plot((z.lower+z.upper)/2,z.RMSE/scale[t],'o-',label=t,c=col)
        ax.set(xlabel=feature,ylabel='RMSE / training target SD')
    axes.flat[0].legend();fig.suptitle('Intermediate-radius error in training-defined input bins',y=1.01);figure('task6','error_by_input.png',fig)
    support=read('task6','support_diagnostics.csv');sel=json.loads((JOEY/'task6/results/final_model.json').read_text())['run']
    p=pd.read_csv(GENERATED/'task6_predictions.csv.gz');p=p.loc[p.run.eq(sel)&p.cohort.eq('intermediate_varied')].merge(support[['input_hash','neighbor_distance','sparse']],on='input_hash')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,t in zip(axes,TARGETS):
        z=p.loc[p.target.eq(t)];ax.scatter(z.neighbor_distance,np.abs(z.prediction-z.truth)/scale[t],s=9,alpha=.5,c=np.where(z['sparse'],COLORS[2],COLORS[0]))
        ax.set(title=LABELS[t],xlabel='Distance to 5th training neighbor',ylabel='Absolute error / training SD',yscale='symlog',ylim=(0,None))
    axes[0].scatter([],[],c=COLORS[0],label='Within support threshold')
    axes[0].scatter([],[],c=COLORS[2],label='Sparse by neighbor distance')
    axes[0].legend(fontsize=7)
    fig.suptitle('Sparse support and poor prediction are separate measurements',y=1.04);figure('task6','support_vs_error.png',fig)


def task7_figures():
    m=read('task7','metrics.csv');names=['original_6_features','wider_6_features','wider_qs_6_features','wider_qs_8_features']
    short=['Original','Wider','Wider + q/s runs\n6 inputs','Wider + q/s runs\n8 inputs'];fig,axes=plt.subplots(1,3,figsize=(13,4.1))
    for ax,t in zip(axes,TARGETS):
        vals=[m.loc[m.cohort.eq('second_varied')&m.target.eq(t)&m.model.eq(name),'RMSE'].iloc[0] for name in names]
        ax.bar(np.arange(4),vals,color=COLORS);ax.set_xticks(np.arange(4),short,rotation=25,ha='right');ax.set(title=LABELS[t],ylabel='Second-discharge RMSE')
    figure('task7','transfer_comparison.png',fig)
    p=read('task7','profile_predictions.csv');fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,t in zip(axes,TARGETS):
        for name,color in [(names[0],COLORS[0]),(names[-1],COLORS[-1])]:
            z=p.loc[p.model.eq(name)&p.target.eq(t)].sort_values('RMIN_LOC');ax.plot(z.RMIN_LOC,z.prediction,'o-',c=color,label=name)
            if name==names[-1]:
                ax.fill_between(z.RMIN_LOC,z.lower,z.upper,color=color,alpha=.15);ax.plot(z.RMIN_LOC,z.truth,'k.--',label='TGLF')
        ax.set(title=LABELS[t],xlabel='r/a',ylabel='Gyro-Bohm flux')
    axes[0].legend(fontsize=6);figure('task7','second_profile.png',fig)
    g=read('task7','geometry_shift.csv');fig,axes=plt.subplots(2,3,figsize=(13,6.5))
    for ax,(feat,z) in zip(axes.flat,g.groupby('feature',sort=False)):
        z=z.sort_values('RMIN_LOC');ax.plot(z.RMIN_LOC,z.original,'o-',label='128913');ax.plot(z.RMIN_LOC,z.second,'s--',label='193870');ax.set(title=feat,xlabel='r/a')
    axes.flat[0].legend();figure('task7','geometry_shift.png',fig)


def table5():
    m=read('task5','metrics.csv');e=m.loc[m.model.eq('ensemble')].copy()
    b=m.loc[m.model.eq('mean_baseline'),['cohort','target','RMSE']].rename(columns={'RMSE':'baseline_RMSE'})
    e=e.merge(b,on=['cohort','target']);e['RMSE_reduction_percent']=100*(1-e.RMSE/e.baseline_RMSE)
    return e[['cohort','target','n','RMSE','RMSE_reduction_percent','R2','coverage90','mean_width']]


def text5():
    m=table5();s=json.loads((JOEY/'task5/results/selection.json').read_text());out=[]
    out.append(f"Validation selected hidden layers **{'–'.join(map(str,s['config']['widths']))}**, with **{s['config']['mode']}** particle-flux treatment. Each final ensemble has three independently initialized networks. Heat targets use log1p so zero heat flux remains defined; negative particle flux is retained.")
    for label in ['test','intermediate_varied']:
        f=m.loc[m.cohort.eq(label)];out.append(f"**{label}:** "+'; '.join(f"{r.target}: RMSE {r.RMSE:.3g}, {r.RMSE_reduction_percent:.1f}% below the mean baseline, coverage {100*r.coverage90:.1f}%" for r in f.itertuples())+'.')
    worst=read('task5','radius_metrics.csv');worst=worst.loc[worst.model.eq('ensemble')].sort_values('coverage90').iloc[0]
    out.append(f"The lowest local coverage is **{100*worst.coverage90:.1f}%** for **{worst.target} at r/a={worst.RMIN_LOC:.3f}**. Random-test calibration does not guarantee coverage at new radii. Electron heat-flux tails can dominate RMSE; compare MAE and per-radius errors as well.")
    scale=np.array(json.loads((JOEY/'task5/results/calibration.json').read_text())['floor'])/.02
    z=m.loc[m.cohort.eq('intermediate_varied')].copy();z['nRMSE']=[r.RMSE/scale[TARGETS.index(r.target)] for r in z.itertuples()]
    hardest=z.loc[z.nRMSE.idxmax()]
    local=read('task5','radius_metrics.csv');local=local.loc[local.model.eq('ensemble')&local.target.eq(hardest.target)].sort_values('RMSE',ascending=False).iloc[0]
    out.append(f"After normalizing by training target SD, **{hardest.target} is hardest** on intermediate-radius runs (nRMSE **{hardest.nRMSE:.3f}**); its largest per-radius RMSE is **{local.RMSE:.3g} at r/a={local.RMIN_LOC:.3f}**.")
    return '\n\n'.join(out)


def text6():
    runs=read('task6','training_runs.csv');choice=read('task6','width_selection.csv');curves=read('task6','learning_curves.csv').merge(choice[['n_train','width']],on=['n_train','width'])
    agg=curves.loc[curves.cohort.eq('test')].groupby('n_train').nRMSE.mean();sizes=sorted(agg.index)
    out=[f"The selected-width ensembles' mean normalized test RMSE changes from **{agg.loc[sizes[0]]:.3f} at {sizes[0]:,} cases** to **{agg.loc[sizes[-1]]:.3f} at {sizes[-1]:,}**. All sizes use the full training pool's target SD as a common normalization; test results do not choose widths."]
    out.append('Validation-selected widths: '+', '.join(f"{int(r.n_train):,} cases → {int(r.width)} units/layer" for r in choice.itertuples())+'.')
    z=runs.merge(choice[['n_train','width']],on=['n_train','width']);z['gap']=z.validation_nRMSE-z.train_nRMSE;w=z.groupby('n_train').gap.mean().idxmax()
    out.append(f"The largest selected-model train–validation gap occurs at **{w:,} cases**. This measures sample sensitivity and overfitting; a larger network is not justified solely because training error is lower.")
    estimates=json.loads((JOEY/'task6/results/sample_scaling.json').read_text())
    for r in estimates:
        mult=r['training_multiplier_to_halve_error'];out.append(f"For {r['target']}, a last-three-size validation power-law fit gives "+(f"a rough **{mult:.1f}× total training-size multiplier**, or **{max(0,int(np.ceil((mult-1)*sizes[-1]))):,} additional training cases**, to halve RMSE." if mult is not None else 'no decreasing trend from which to estimate a halving size.')+' This is an extrapolation, not a promised result; numerical TGLF error, heavy tails, and regime coverage can set a floor.')
    out.append('Widths are selected separately at each sample size, so the scaling estimate describes this adaptive model family rather than a pure fixed-architecture data law. Training points come from the 13 original radii. Intermediate radii therefore have no exact-radius training samples even when the five physical inputs look familiar. Neighbor distance estimates support, while observed held-out error measures prediction quality; neither should substitute for the other.')
    return '\n\n'.join(out)


def text7():
    m=read('task7','metrics.csv');out=[]
    for t in TARGETS:
        z=m.loc[m.cohort.eq('second_varied')&m.target.eq(t)].set_index('model');a=z.loc['original_6_features'];w=z.loc['wider_6_features'];q=z.loc['wider_qs_8_features']
        out.append(f"**{t}:** second-discharge RMSE is **{a.RMSE:.3g}** for the frozen original model, **{w.RMSE:.3g}** after wider-range training, and **{q.RMSE:.3g}** after q/shear-varied training with eight inputs. Their 90% interval coverages are **{100*a.coverage90:.1f}%**, **{100*w.coverage90:.1f}%**, and **{100*q.coverage90:.1f}%**, respectively.")
        baseline=z.loc['mean_baseline']
        out.append(f"The original training-mean baseline has RMSE **{baseline.RMSE:.3g}** for {t}; the frozen original ensemble "+('improves on it.' if a.RMSE<baseline.RMSE else 'does not improve on it.'))
    control=m.loc[m.cohort.eq('second_varied')&m.model.isin(['wider_qs_6_features','wider_qs_8_features'])]
    out.append('The six-versus-eight-input comparison uses the same q/shear-varied cases, architecture and seeds, isolating the contribution of exposing q and shear. The original-versus-wider comparison changes both sample size and input coverage, so it does not isolate a pure range effect.')
    factors=read('task7','profile_factor_coverage.csv');out.append(f"**{int(factors.outside_local_range.sum())} of {len(factors)}** radius-specific input checks for the second profile fall outside the original Task 4 factor ranges. Global min/max overlap can conceal these local gaps.")
    out.append('The second discharge changes more than q and shear: elongation, triangularity, major radius, and radial shifts also differ. Adding q/shear cannot encode all of that geometry. Coverage and width–error correlation are checked separately: wider or correlated error bars can still miss systematic bias. These remain TGLF-surrogate tests, not CGYRO validation.')
    out.append('All second-discharge cases were excluded from fitting, early stopping and interval calibration. Wider-range and q/shear cases are existing mentor-shared simulations of shot 128913, not simulations generated or answers inferred by this analysis.')
    return '\n\n'.join(out)


def all_figures():task5_figures();task6_figures();task7_figures()
if __name__=='__main__':all_figures()
