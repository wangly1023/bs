"""Validation diagnostics. Thresholds depend on training inputs only."""
import numpy as np,pandas as pd
from evaluate import root,out,save,read
def main():
    d=read(out/'all_validation.csv')
    with np.load(root/'dev.npz') as f:
        k=f['tr']
        assert k.sum()==1180 and f['T'].max()==np.datetime64('2025-06-28')
        cutoff=pd.DataFrame({'location':f['S'][k],'train_last_max':f['X'][k,-1]}).groupby('location').max().reset_index()
        m=f['Y'][k].max()
    save('train_ceiling',cutoff)
    d=d.merge(cutoff,how='left',on='location',validate='many_to_one')
    assert d.train_last_max.notna().all()
    d['err']=d.prediction-d.actual
    d['ae']=abs(d.err)
    d['op']=d.err.clip(lower=0)
    d['un']=(-d.err).clip(lower=0)
    d['state_band']=np.where(d['last']>d.train_last_max,'above','within')
    d['global_band']=np.where(d['last']>m,'above','within')
    d['outcome']=np.where(d.actual>d['last'],'rise','not_rise')
    rows=[]
    for name,subset in [('primary',d[d.seed<=44]),('extended',d[d.model.map(d.groupby('model').seed.nunique()).eq(10)])]:
        for key in ('state_band','global_band','outcome'):
            t=subset if key!='outcome' else subset[subset.phase=='B']
            h=t.groupby(['model','seed',key]).agg(n=('actual','size'),weeks=('target_date','nunique'),mae=('ae','mean'),bias=('err','mean'),over=('op','mean'),under=('un','mean')).reset_index()
            h=h.rename(columns={key:'stratum'})
            a=h.groupby(['model','stratum']).agg(seeds=('seed','size'),n=('n','first'),weeks=('weeks','first'),mae=('mae','mean'),bias=('bias','mean'),over=('over','mean'),under=('under','mean')).reset_index()
            rows.append(a.assign(scope=name,group=key))
    save('breakdown',pd.concat(rows,ignore_index=True))
    b=d[d.model=='M0']
    assert (b.state_band=='above').sum()==80 and len(b)==520
    save('validation_keys',b[['location','target_date','actual','last','phase','r','delta_r','train_last_max','state_band','global_band']])
    a=read(out/'paired_seed.csv')
    sens=[]
    for (l,r),g in a.groupby(['left','right']):
        for v in (g[g.seed<=44],g):
            if v is g and len(v)==3:continue
            for seed in v.seed:
                sens.append(dict(left=l,right=r,seeds=len(v),omitted=seed,delta=v[v.seed!=seed].delta.mean()))
    save('omit_seed',pd.DataFrame(sens))
    import json
    hist=json.loads((root/'archive/frozen_history.json').read_text())
    hist.update(json.loads((root/'M4Q/history.json').read_text()))
    rows=[];best=[]
    for k,g in hist.items():
        model,ss=k.rsplit('_',1)
        if model=='M4-S': continue
        seed=int(ss)
        v=d[(d.model==model)&(d.seed==seed)]
        assert len(v)==520 and abs(v.ae.mean()-g['best'])<1e-6
        assert g['best_epoch']==np.argmin([row['mae'] for row in g['hist']])+1
        best.append(dict(model=model,seed=seed,epochs=len(g['hist']),best_epoch=g['best_epoch'],mae=g['best']))
        for epoch in g['hist']:
            rows.append(dict(model=model,seed=seed,epoch=epoch['epoch'],mae=epoch['mae'],rmse=epoch['rmse'],bias=epoch['bias']))
    save('frozen_epochs',pd.DataFrame(rows))
    save('frozen_selection',pd.DataFrame(best))
if __name__=='__main__':main()
