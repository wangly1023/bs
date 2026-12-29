"""Recompute all tables from best predictions. Requires NumPy only."""
import numpy as np
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'results'
def read(name):return json.loads((out/name).read_text(encoding='utf8'))
cfg=read('protocol.json')
hist=read('history.json')
res=read('finished.json')['results']
groups,seeds=cfg['groups'],cfg['seeds']
assert len(res)==9
with np.load(root/'dev.npz',allow_pickle=False) as data:
    va=data['va']
    X,Y,S,T=[data[k][va] for k in ['X','Y','S','T']]
assert len(Y)==520 and len(set(zip(S,T)))==520
last=X[:,-1]
u=np.log1p(X)
r=(u[:,-1]-u[:,-3])/2
delta=r-(u[:,-2]-u[:,-4])/2
phase=np.where(r<=0,'C',np.where(delta<0,'B','A'))
def write(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def metrics(pred,i):
    err=pred[i]-Y[i]
    return dict(n=len(err),mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),bias=err.mean(),
                trend=(np.sign(np.floor(pred[i]+.5)-last[i])==np.sign(Y[i]-last[i])).mean())
rows=[]; details=[]; best=[]; epochs=[];preds={}
parts={'all':np.ones(len(Y),dtype=bool),**{k:phase==k for k in 'ABC'},**{'state_'+s:S==s for s in np.unique(S)}}
for g in groups:
    for seed in seeds:
        key=f'{g}_{seed}'
        info=res[key]
        pred=np.load(out/(key+'.npy'),allow_pickle=False)
        assert np.isfinite(pred).all() and (pred>=0).all()
        assert (out/(key+'.pt')).is_file()
        assert abs(metrics(pred,parts['all'])['mae']-info['mae'])<1e-7
        assert abs(min(t['mae'] for t in hist[key]['hist'])-info['mae'])<1e-7
        assert info['reload_max_gap']<0.01, info
        preds[g,seed]=pred
        best.append(dict(model=g,seed=seed,**info))
        epochs.extend(dict(model=g,seed=seed,**t) for t in hist[key]['hist'])
        for k,i in parts.items():
            rows.append(dict(model=g,seed=seed,subset=k,**metrics(pred,i)))
        for j in range(len(Y)):
            details.append(dict(location=S[j],target_date=T[j],model=g,seed=seed,actual=Y[j],last=last[j],prediction=pred[j],
                                error=pred[j]-Y[j],phase=phase[j],r=r[j],delta_r=delta[j],pred_log_change=np.log1p(pred[j])-u[j,-1]))
assert len(details)==4680
write('validation',details);write('training',epochs);write('best',best);write('by_seed',rows)
summary=[]
for k,i in parts.items():
    for g in groups:
        v=[a for a in rows if a['model']==g and a['subset']==k]
        row=dict(model=g,subset=k,n=int(i.sum()))
        for m in ['mae','rmse','bias','trend']:
            z=[a[m] for a in v]
            row[m]=np.mean(z);row[m+'_sd']=np.std(z,ddof=1)
        summary.append(row)
write('summary',summary[:3]);write('subgroups',summary)
pairs=[]
for a,b in [(groups[1],groups[0]),(groups[2],groups[0]),(groups[1],groups[2])]:
    err=np.array([abs(preds[a,s]-Y)-abs(preds[b,s]-Y) for s in seeds])
    for k,i in parts.items():
        ds=err[:,i].mean(1)
        pairs.append(dict(model=a,reference=b,subset=k,n=int(i.sum()),delta_mae=ds.mean(),seed_sd=ds.std(ddof=1),
                          **{f'diff_{s}':v for s,v in zip(seeds,ds)},seed_wins=int((ds<0).sum())))
write('paired',pairs)
for row in summary[:3]: print(row)
print('Verified 9 checkpoints and 4680 predictions.')
