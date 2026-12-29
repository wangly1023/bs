"""Paired weekly sensitivity for chosen contrasts. Conditional on saved predictions."""
from pathlib import Path
import pandas as pd,numpy as np
from evaluate import out,save,read
def main():
    k=read(out/'paired_week.csv')
    rng=np.random.default_rng(20261223)
    detail=[]
    g=k.groupby(['left','right','seeds'],sort=False)
    groups=list(g)
    vals=np.column_stack([v.sort_values('week').delta.to_numpy() for c,v in groups])
    assert vals.shape[0]==52
    for length in (2,4,8):
        st=rng.integers(0,52,(10000,int(np.ceil(52/length))))
        ix=((st[:,:,None]+np.arange(length))%52).reshape(10000,-1)[:,:52]
        wt=np.stack([(ix==i).sum(1) for i in range(52)],1)/52
        draws=wt@vals
        for j,((l,r,n),v) in enumerate(groups):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            detail.append(dict(left=l,right=r,seeds=n,length=length,estimate=vals[:,j].mean(),p025=lo,p975=hi))
    save('week_block_diagnostic',pd.DataFrame(detail))
    v=read(out/'all_validation.csv')
    levels=['seed','target_date','location','phase']
    v['ae']=abs(v.prediction-v.actual)
    z=v.pivot(index=levels,columns='model',values='ae')
    d=pd.DataFrame({'D_F_vs_none':z['M2-D']-z['M1-D'],'level_F_vs_none':z['M2']-z['M1'],'D_F_vs_Q':z['M2-D']-z['M2-Q-D'],'level_F_vs_Q':z['M2']-z['M2-Q']}).dropna()
    d['change_F_none']=d.D_F_vs_none-d.level_F_vs_none
    d['change_F_Q']=d.D_F_vs_Q-d.level_F_vs_Q
    save('interaction_seed',d.groupby(level=0).mean().reset_index())
    save('interaction_stage',d.groupby(level=[0,3]).mean().reset_index())
    # Leave out each non-circular four-week block (no model refitting).
    dates=np.array(sorted(v.target_date.unique()))
    rec=[]
    for i in range(49):
        vals2=(vals.sum(0)-vals[i:i+4].sum(0))/48
        for j,((l,r,n),_) in enumerate(groups):
            rec.append(dict(left=l,right=r,seeds=n,from_week=dates[i],to_week=dates[i+3],delta=vals2[j]))
    save('drop4',pd.DataFrame(rec))
if __name__=='__main__':main()
