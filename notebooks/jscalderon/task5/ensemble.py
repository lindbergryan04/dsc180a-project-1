"""Joey's Task 2 GELU networks with Task 3-style independently calibrated intervals."""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_pipeline import FEATURES,TARGETS,GENERATED,write_json

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

@dataclass(frozen=True)
class Config:
    widths: tuple = (64,64,64)
    mode: str = 'log'
    epochs: int = 350
    patience: int = 45
    batch: int = 512
    lr: float = .001
    weight_decay: float = .0001
    seeds: tuple = (42,43,44)


def x_values(frame,features):
    x=frame[features].to_numpy(dtype=float).copy()
    x[:,features.index('XNUE')]=np.log10(x[:,features.index('XNUE')])
    return x


class TargetScale:
    def fit(self,y,mode):
        self.mode=mode;self.gamma_scale=max(np.median(np.abs(y[:,2])),1e-6)
        self.scaler=StandardScaler().fit(self.forward(y));return self
    def forward(self,y):
        y=np.asarray(y).copy();y[:,:2]=np.log1p(y[:,:2])
        if self.mode=='asinh':y[:,2]=np.arcsinh(y[:,2]/self.gamma_scale)
        return y
    def transform(self,y):return self.scaler.transform(self.forward(y))
    def inverse(self,z):
        y=self.scaler.inverse_transform(z);y[:,:2]=np.expm1(y[:,:2])
        if self.mode=='asinh':y[:,2]=np.sinh(y[:,2])*self.gamma_scale
        return y


def make_model(features,config):
    layers=[];last=len(features)
    for width in config.widths:layers.extend([nn.Linear(last,width),nn.GELU()]);last=width
    return nn.Sequential(*layers,nn.Linear(last,3))


def train_member(config,train,validation,features,seed):
    start=time.perf_counter();torch.manual_seed(seed);rng=np.random.default_rng(seed)
    xs=StandardScaler().fit(x_values(train,features))
    ys=TargetScale().fit(train[TARGETS].to_numpy(),config.mode)
    x=torch.tensor(xs.transform(x_values(train,features)),dtype=torch.float32)
    y=torch.tensor(ys.transform(train[TARGETS]),dtype=torch.float32)
    xv=torch.tensor(xs.transform(x_values(validation,features)),dtype=torch.float32)
    truth=validation[TARGETS].to_numpy();scale=np.maximum(train[TARGETS].std(ddof=0).to_numpy(),1e-8)
    model=make_model(features,config);opt=torch.optim.AdamW(model.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    best=float('inf');best_epoch=0;state=None;history=[]
    for epoch in range(1,config.epochs+1):
        model.train();total=0
        for idx in np.array_split(rng.permutation(len(train)),int(np.ceil(len(train)/config.batch))):
            opt.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(model(x[idx]),y[idx]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),10);opt.step();total+=loss.item()*len(idx)
        if epoch%5==0 or epoch==1:
            model.eval()
            with torch.inference_mode():pred=ys.inverse(model(xv).numpy())
            score=float(np.mean(np.sqrt(np.mean((pred-truth)**2,axis=0))/scale))
            history.append([epoch,total/len(train),score])
            if np.isfinite(score) and score<best-1e-6:best=score;best_epoch=epoch;state=copy.deepcopy(model.state_dict())
            if epoch-best_epoch>=config.patience:break
    if state is None:raise RuntimeError('No finite validation checkpoint')
    model.load_state_dict(state);model.eval()
    return {'model':model,'xs':xs,'ys':ys,'seed':seed,'best_epoch':best_epoch,
            'history':history,'seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters())}


def fit(config,train,validation,features,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    identity={'config':asdict(config),'features':features,'train':train.input_hash.tolist(),
              'validation':validation.input_hash.tolist(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    file=folder/'model.joblib'
    import joblib
    if file.exists():
        obj=joblib.load(file)
        if obj['fingerprint']!=fingerprint:raise ValueError(f'Run identity changed: use a new output directory: {folder}')
        return obj
    members=[]
    for seed in config.seeds:
        m=train_member(config,train,validation,features,seed);members.append(m)
    obj={'members':members,'features':features,'config':asdict(config),'fingerprint':fingerprint,
         'train_scale':np.maximum(train[TARGETS].std(ddof=0).to_numpy(),1e-8),
         'baseline':train[TARGETS].mean().to_numpy()}
    joblib.dump(obj,file)
    pd.DataFrame([{'seed':m['seed'],'epoch':e,'loss':loss,'validation_nrmse':score}
                  for m in members for e,loss,score in m['history']]).to_csv(folder/'history.csv',index=False)
    return obj


def predict(obj,frame):
    x=x_values(frame,obj['features']);pred=[]
    for m in obj['members']:
        with torch.inference_mode():
            values=m['model'](torch.tensor(m['xs'].transform(x),dtype=torch.float32)).numpy()
        pred.append(m['ys'].inverse(values))
    pred=np.stack(pred);return pred.mean(axis=0),pred.std(axis=0,ddof=1) if len(pred)>1 else np.zeros_like(pred[0])


def conformal_quantile(scores,coverage=.9):
    n=len(scores);rank=int(np.ceil((n+1)*coverage))
    if rank>n:raise ValueError('Too few calibration cases for requested coverage')
    return np.sort(scores,axis=0)[rank-1]


def calibrate(obj,calibration):
    mean,sd=predict(obj,calibration);floor=.02*obj['train_scale']
    factor=conformal_quantile(np.abs(calibration[TARGETS].to_numpy()-mean)/(sd+floor))
    bfactor=conformal_quantile(np.abs(calibration[TARGETS].to_numpy()-obj['baseline'])/obj['train_scale'])
    return {'factor':factor,'floor':floor,'baseline_half':bfactor*obj['train_scale'],'n':len(calibration)}


def forecast(obj,frame,calibration,model='ensemble'):
    if model=='mean_baseline':
        mu=np.tile(obj['baseline'],(len(frame),1));half=np.tile(calibration['baseline_half'],(len(frame),1));sd=np.zeros_like(mu)
    else:
        mu,sd=predict(obj,frame);half=(sd+calibration['floor'])*calibration['factor']
    rows=[]
    for j,t in enumerate(TARGETS):
        f=frame[['case_id','input_hash','RMIN_LOC']].copy()
        f['target']=t;f['truth']=frame[t].to_numpy();f['prediction']=mu[:,j]
        f['lower']=mu[:,j]-half[:,j];f['upper']=mu[:,j]+half[:,j];f['member_sd']=sd[:,j]
        f['model']=model;rows.append(f)
    return pd.concat(rows,ignore_index=True)


def metrics(predictions,group=('model','target')):
    rows=[]
    for key,g in predictions.groupby(list(group),sort=False):
        if not isinstance(key,tuple):key=(key,)
        err=g.prediction-g.truth;lower=g.lower;upper=g.upper
        interval=(upper-lower)+20*np.maximum(lower-g.truth,0)+20*np.maximum(g.truth-upper,0)
        rows.append({**dict(zip(group,key)),'n':len(g),'MAE':mean_absolute_error(g.truth,g.prediction),
          'RMSE':np.sqrt(mean_squared_error(g.truth,g.prediction)),'R2':r2_score(g.truth,g.prediction) if len(g)>1 else np.nan,
          'bias':err.mean(),'error_sd':err.std(ddof=0),'coverage90':((g.truth>=lower)&(g.truth<=upper)).mean(),
          'mean_width':(upper-lower).mean(),'interval_score90':interval.mean()})
    return pd.DataFrame(rows)


def val_score(obj,frame):
    p,_=predict(obj,frame)
    return float(np.mean(np.sqrt(np.mean((p-frame[TARGETS].to_numpy())**2,axis=0))/obj['train_scale']))
