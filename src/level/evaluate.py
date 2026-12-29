"""Score saved forecasts without reading any test labels or loading Qwen."""
from pathlib import Path
import numpy as np
import pandas as pd
import json,hashlib,argparse
ROOT=Path(__file__).resolve().parent
groups=['M1','M2','M3','M4']
seeds=[42,43,44]
pairs=[('M4','M3'),('M4','M2'),('M2','M1')]
def scores(t):
    e=(t.prediction-t.actual).to_numpy()
    trend=(np.sign(np.floor(t.prediction+.5)-t["last"])==np.sign(t.actual-t["last"])).mean()
    return dict(n=len(e),mae=abs(e).mean(),rmse=np.sqrt((e**2).mean()),trend=trend,
                bias=e.mean(),over_rate=(e>0).mean(),over_amount=np.maximum(0,e).mean(),
                worst5_sse=np.sort(e**2)[-int(np.ceil(.05*len(e))):].sum()/(e**2).sum() if np.any(e) else np.nan)
def keyed(df,keys,fn):
    return pd.DataFrame([dict(zip(keys,kk),**fn(v)) for kk,v in df.groupby(keys,sort=False)])
def make_tables(df):
    n=len(df.drop_duplicates(['location','target_date']))
    assert n==520 and not df.duplicated(['location','target_date','model','seed']).any()
    assert df.groupby(['model','seed']).size().eq(n).all()
    df=df.copy()
    df['err']=(df.prediction-df.actual).abs()
    k=['model','seed']
    per=keyed(df,k,scores)
    state=keyed(df,k+['location'],scores)
    base=state[state.model=='M0'].set_index('location').mae
    state['gain_vs_M0_pct']=100*(1-state.mae/state.location.map(base).replace(0,np.nan))
    phase=keyed(df,k+['phase'],scores)
    low=keyed(df[df.low],k,scores)
    low['phase']='low'
    phase=pd.concat([phase,low],ignore_index=True)
    compare=[]
    weekly=[]
    state_pairs=[]
    for g,h in pairs:
        for seed in seeds:
            def select(group):
                return df[(df.model==group)&(df.seed==seed)].set_index(['location','target_date']).sort_index()
            a,b=select(g),select(h)
            if a.empty or b.empty:continue
            assert a.index.equals(b.index) and np.array_equal(a.actual,b.actual)
            delta=a.err-b.err
            by=delta.groupby(level=0).mean()
            wk=delta.groupby(level=1).mean()
            compare.append(dict(group=g,reference=h,seed=seed,delta_mae=delta.mean(),gain_pct=-100*delta.mean()/b.err.mean(),
                                states_better=(by<0).sum(),weeks_better=(wk<0).sum(),n=len(a)))
            for s,d in by.items():state_pairs.append(dict(group=g,reference=h,seed=seed,location=s,delta_mae=d))
            for w,d in wk.items():weekly.append(dict(group=g,reference=h,seed=seed,target_date=w,delta_mae=d))
    summary=per.groupby('model',sort=False).agg(mae=('mae','mean'),mae_sd=('mae','std'),rmse=('rmse','mean'),
        rmse_sd=('rmse','std'),trend=('trend','mean'),bias=('bias','mean'),seeds=('mae','size')).reset_index()
    return dict(metrics=per,summary=summary,state=state,phase=phase,paired=pd.DataFrame(compare),
                paired_by_state=pd.DataFrame(state_pairs),paired_by_week=pd.DataFrame(weekly))
def main(folder,quick=False):
    with np.load(ROOT/'dev.npz',allow_pickle=False) as z:
        X,Y,S,T,tr,va=(z[k] for k in ['X','Y','S','T','tr','va'])
    assert len(Y)==1700 and va.sum()==520 and T.max()==np.datetime64('2025-06-28')
    u=np.log1p(X);r=(u[:,-1]-u[:,-3])/2
    delta=r-(u[:,-2]-u[:,-4])/2
    m=np.maximum(0,np.expm1(u[:,-1]+r))
    thresholds={s:np.quantile(X[tr&(S==s),-1],.25) for s in np.unique(S)}
    def use(g):
        return folder/('gru' if g in ('M1','M2') else 'qwen')
    panels=[];summary=[];hist=[]
    def emit(g,seed,pred):
        panels.append(pd.DataFrame(dict(location=S[va],target_date=T[va].astype(str),model=g,seed=seed,
               actual=Y[va],last=X[va,-1],r=r[va],delta_r=delta[va],prediction=pred,
               phase=np.where(r[va]<=0,'flat_falling',np.where(delta[va]<0,'slowing','rising')),
               low=X[va,-1]<=np.array([thresholds[s] for s in S[va]]))))
    emit('M0',0,X[va,-1])
    emit('E',0,m[va])
    for g in groups:
        path=use(g)
        if not (path/'finished.json').exists() and quick:continue
        meta=json.loads((path/'finished.json').read_text())['results']
        train=json.loads((path/'history.json').read_text())
        for s in seeds:
            key=g+'_'+str(s)
            pred=np.load(path/(key+'.npy'),allow_pickle=False)
            assert np.isclose(np.abs(pred-Y[va]).mean(),meta[key]['mae'])
            assert np.isclose(min(h['mae'] for h in train[key]['hist']),meta[key]['mae'])
            hist.extend([dict(model=g,seed=s,**row) for row in train[key]['hist']])
            summary.append(dict(model=g,seed=s,**meta[key]))
            emit(g,s,pred)
    df=pd.concat(panels,ignore_index=True)
    dest=folder/'results'
    dest.mkdir(exist_ok=True)
    result=make_tables(df)
    for k,v in dict(**result,validation=df,training=pd.DataFrame(hist),best=pd.DataFrame(summary)).items():
        v.to_csv(dest/(k+'.csv'),index=False,encoding='utf-8-sig')
    print(result['summary'].round(4).to_string(index=False))
    print(result['paired'].round(4).to_string(index=False))
    if quick:return
    assert len(df)==14*520 and len(result['paired'])==9
    files=[p for group in ('gru','qwen') for p in (folder/group).iterdir() if p.suffix in ('.json','.npz','.pt','.txt') and p.name!='resume.pt']
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    lock=dict(available_last_target='2025-06-28',train_end='2024-06-29',groups=groups,seeds=seeds,
         primary='mean of abs(M4 - observed) minus abs(M3 - observed) on identical state weeks, per seed',
         secondary='M4 vs M2, M2 vs M1',selection='lowest unrounded person-scale validation MAE, first occurrence',
         low_thresholds=thresholds,phase=['r>0 and delta>=0','r>0 and delta<0','r<=0'],growth_window=2,
         artifacts={p.relative_to(folder).as_posix():sha(p) for p in sorted(files)},
         scripts={k:sha(ROOT/k) for k in ['model.py','data.py','run.py','evaluate.py','dev.npz']})
    (dest/'protocol_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,default=ROOT)
    ap.add_argument('--quick',action='store_true')
    opt=ap.parse_args()
    main(opt.folder,opt.quick)

