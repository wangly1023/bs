"""Offline re-score, including state-week pairing. Python + NumPy + pandas."""
import numpy as np,pandas as pd,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
A=root/'archive'
out=root/'results'
def read(f):
    return pd.read_csv(f,dtype={'location':str},float_precision='round_trip')
def jsonload(f): return json.loads(f.read_text(encoding='utf8'))
def save(name,df):df.to_csv(out/(name+'.csv'),encoding='utf-8-sig',index=False)
def prepare():
    assert hashlib.sha256((root/'dev.npz').read_bytes()).hexdigest()==jsonload(root/'qwen/protocol.json')['dev_sha256']
    with np.load(root/'dev.npz',allow_pickle=False) as dat:
        X,Y,S,T,tr,va=[dat[k] for k in ('X','Y','S','T','tr','va')]
    assert (tr^va).all() and tr.sum()==1180 and va.sum()==520
    assert T[tr].max()==np.datetime64('2024-06-29') and T[va].min()==np.datetime64('2024-07-06') and T.max()==np.datetime64('2025-06-28')
    u=np.log1p(X)
    r=(u[:,-1]-u[:,-3])/2
    dr=r-(u[:,-2]-u[:,-4])/2
    lev=np.log1p(Y)
    phase=np.where(r<=0,'C',np.where(dr<0,'B','A'))
    base=pd.DataFrame(dict(location=S[va],target_date=T[va].astype(str),actual=Y[va],last=X[va,-1],phase=phase[va],r=r[va],delta_r=dr[va]))
    assert base.phase.value_counts().to_dict()=={'A':137,'B':89,'C':294}
    assert len(base.drop_duplicates(['location','target_date']))==520
    return base,u,lev,tr,va
def ridge(u,lev,tr,va,delta=True):
    b=(lev-u[:,-1] if delta else lev)[tr]
    m=u[tr].mean(0)
    z=u[tr]-m
    w=np.linalg.solve(z.T@z+np.eye(8),z.T@(b-b.mean()))
    a=b.mean()-m@w
    p=np.expm1(a+u[va]@w+(u[va,-1] if delta else 0.))
    return np.maximum(p,0.),np.r_[a,w]
def collect(include_q=True):
    base,u,lev,tr,va=prepare()
    # Level predictions are keyed by (model, seed) in the paper archive.
    frames=[]
    histories=[]
    best=[]
    params=[]
    def add(g,s,p,src):
        assert np.isfinite(p).all() and p.shape==(520,) and np.min(p)>=0
        frames.append(base.assign(model=g,seed=s,prediction=p,source=src))
    with np.load(root.parents[1]/'repro/validation.npz',allow_pickle=False) as dat:
        va_ref=dat['va']
        for col,key in [('location','S'),('target_date','T'),('actual','Y')]:
            values=dat[key][va_ref]
            assert np.array_equal(base[col],values.astype(str) if key=='T' else values)
        for g,seed,p in zip(dat['names'],dat['seeds'],dat['pred']):
            if g in ('M0','E','M1','M2','M2-Q','M3','M4'):
                add(str(g),int(seed),p,'paper')
    for diff in (True,):
        g='Ridge-8' if diff else 'Ridge-level'
        p,w=ridge(u,lev,tr,va,diff)
        add(g,0,p,'analytical')
        params.append([g,*w])
    save('ridge_parameters',pd.DataFrame(params,columns=['model','intercept']+['log_t'+str(k) for k in range(-7,1)]))
    def register(g,s,p,z,h,gap):
        assert len(h)==z['epochs'] and z['best_epoch']==np.argmin([m['mae'] for m in h])+1
        assert len(h)==30 or len(h)-z['best_epoch']==5
        assert abs(np.mean(abs(p-base.actual))-z['mae'])<1e-7 and gap<1.
        best.append(dict(model=g,seed=s,epochs=len(h),best_epoch=z['best_epoch'],mae=z['mae'],rmse=z['rmse'],bias=z['bias'],reload_max_gap=gap))
        for m in h: histories.append(dict(model=g,seed=s,epoch=m['epoch'],loss=m.get('huber',m.get('train_loss')),mae=m['mae'],rmse=m['rmse'],bias=m['bias']))
        add(g,s,p,'new')
    folder=root/'delta'
    for s in range(42,52):
        for g in ['M1','M2','M2-Q']:
            inits=[]
            for kind in ['D','R']:
                key=f'{g}-{kind}_{s}'
                z=jsonload(folder/(key+'.json'))
                inits.append(z['init'])
                register(g+'-'+kind,s,np.load(folder/(key+'.npy')),z,z['history'],z['reload_gap'])
            assert inits[0]==inits[1]
    if include_q:
        folder=root/'M4Q'
        meta=jsonload(folder/'finished.json')['results']
        history=jsonload(folder/'history.json')
        for s in [42,43,44]:
            key=f'M4-Q_{s}'
            z=meta[key]
            register('M4-Q',s,np.load(folder/(key+'.npy')),z,history[key]['hist'],z['reload_max_gap'])
    save('training',pd.DataFrame(histories))
    save('best',pd.DataFrame(best))
    combined=pd.concat(frames,ignore_index=True)
    assert not combined.duplicated(['model','seed','location','target_date']).any()
    assert combined.groupby(['model','seed']).size().eq(520).all()
    save('all_validation',combined)
    save('new_validation',combined[combined.source=='new'])
    return combined
def metrics(df):
    e=df.prediction-df.actual
    feb=df.target_date.between('2025-02-01','2025-02-22')
    ret=[]
    for ph,ix in [('all',np.ones(len(df),bool)),('A',df.phase=='A'),('B',df.phase=='B'),('C',df.phase=='C'),('Feb',feb),('other',~feb)]:
        z=df.loc[ix].copy()
        err=e[ix]
        z=z.assign(ae=err.abs(),sq=err**2,err=err,over=(err>0).astype(float),op=err.clip(lower=0),un=(-err).clip(lower=0),
                   hit=(np.sign(np.floor(z.prediction+.5)-z['last'])==np.sign(z.actual-z['last'])).astype(float))
        a=z.groupby(['model','seed'],sort=False).agg(n=('ae','size'),mae=('ae','mean'),mse=('sq','mean'),bias=('err','mean'),
                  over_rate=('over','mean'),over=('op','mean'),under=('un','mean'),trend=('hit','mean')).reset_index()
        a['rmse']=np.sqrt(a.pop('mse'))
        a['phase']=ph
        ret.append(a)
    m=pd.concat(ret,ignore_index=True)
    save('metrics',m)
    for name,sl in [('primary',m.seed<=44),('extended',m.seed>0)]:
        v=m[sl].copy()
        if name=='extended':v=v[v.model.map(v.groupby('model').seed.nunique()).eq(10)]
        result=v.groupby(['model','phase'],sort=False).agg(seeds=('seed','size'),n=('n','first'),mae=('mae','mean'),sd=('mae','std'),rmse=('rmse','mean'),
           bias=('bias','mean'),over=('over','mean'),under=('under','mean'),over_rate=('over_rate','mean'),trend=('trend','mean')).reset_index()
        save('summary_'+name,result)
        print(name,result[result.phase=='all'][['model','seeds','mae','sd','rmse','bias','trend']].round(3).to_string(index=False))
    return m
pairs=[('M4','M4-Q'),('M4-Q','M3'),('M4','M3'),
       ('M2','M1'),('M2','M2-Q'),('M1-D','M1'),('M2-D','M2'),('M2-Q-D','M2-Q'),('M2-D','M1-D'),('M2-D','M2-Q-D'),('M2-Q-D','M1-D'),
       ('M1-D','Ridge-8'),('M2-D','Ridge-8'),('M2-Q-D','Ridge-8'),('M1-R','M1'),('M2-R','M2'),('M2-Q-R','M2-Q'),('M2-R','M1-R'),
       ('M1-D','M1-R'),('M2-D','M2-R'),('M2-Q-D','M2-Q-R'),('M2-D','M4'),('M2-D','M4-Q'),('M4-Q','Ridge-8'),('M4-Q','M2-Q')]
def paired(df):
    a=df.copy()
    a['ae']=(a.prediction-a.actual).abs()
    wide=a.pivot(index=['seed','target_date','location','phase'],columns='model',values='ae')
    bench=wide.loc[0,'Ridge-8']
    byseed=[];results=[];byweek=[];bystate=[]
    for left,right in pairs:
        if left not in wide or right not in wide:continue
        if right=='Ridge-8':
            d=wide[left].dropna().groupby(level=0).apply(lambda y:y.droplevel(0)-bench)
        else:d=(wide[left]-wide[right]).dropna()
        assert len(d) in (1560,5200) and d.notna().all()
        for seed,v in d.groupby(level=0):
            byseed.append(dict(left=left,right=right,seed=seed,delta=v.mean(),**v.groupby(level='phase').mean().to_dict()))
        for size in (3,10):
            if size==10 and len(d)!=5200:continue
            sub=d[d.index.get_level_values(0)<42+size]
            v=sub.groupby(level=0).mean()
            w=sub.groupby(level='target_date').mean()
            st=sub.groupby(level='location').mean()
            for label,t in [('week',w),('state',st)]:
                store=byweek if label=='week' else bystate
                for idx,y0 in t.items():store.append(dict(left=left,right=right,seeds=size,**{label:idx},delta=y0))
            slopes=(w.sum()-w.rolling(4).sum().dropna())/48
            feb=w.index.to_series().between('2025-02-01','2025-02-22')
            results.append(dict(left=left,right=right,seeds=size,delta=v.mean(),sd=v.std(),wins=(v<0).sum(),states=(st<0).sum(),weeks=(w<0).sum(),
                 **sub.groupby(level='phase').mean().to_dict(),Feb=w[feb].mean(),other=w[~feb].mean(),min_drop4=slopes.min(),max_drop4=slopes.max()))
    for k,arr in [('paired',results),('paired_seed',byseed),('paired_week',byweek),('paired_state',bystate)]:save(k,pd.DataFrame(arr))
def run(include_q=True):
    out.mkdir(exist_ok=True)
    z=collect(include_q)
    metrics(z)
    paired(z)
if __name__=='__main__':run()
