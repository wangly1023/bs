from model import *
with np.load(root/'dev.npz',allow_pickle=False) as z:
    X,Y,S,T,tr,va=(z[key] for key in ['X','Y','S','T','tr','va'])
assert len(X)==1700 and tr.sum()==1180 and va.sum()==520 and np.all(tr^va)
assert T[tr].max()<T[va].min() and T.max()==np.datetime64('2025-06-28')
assert len(set(zip(S,T)))==1700 and len(set(S))==10
for s in np.unique(S):
    i=np.where(S==s)[0]
    assert (np.diff(T[i])==np.timedelta64(7,'D')).all()
    assert np.array_equal(X[i[1:],:-1],X[i[:-1],1:]) and np.array_equal(X[i[1:],-1],Y[i[:-1]])
u=np.log1p(X)
r=(u[:,-1]-u[:,-3])/2
delta=r-(u[:,-2]-u[:,-4])/2
M=np.maximum(0,np.expm1(u[:,-1]+r))
F=np.stack([r,delta,np.log1p(M)],-1)
mu=np.log1p(Y[tr]).mean()
sd=np.log1p(Y[tr]).std().clip(min=1e-6)
def undo(z):
    return np.maximum(0,np.expm1(np.asarray(z,dtype=float)*sd+mu))
def score(p):
    a=p-Y[va]
    return {'mae':float(abs(a).mean()),'rmse':float(np.sqrt(np.mean(a*a))),'bias':float(a.mean())}
def scale(z):
    return z[tr].mean(0),np.maximum(z[tr].std(0),1e-6)
fm,fs=scale(F)
sm,ss=scale(u[:,-3:])
q25={s:np.quantile(X[tr&(S==s),-1],.25) for s in np.unique(S)}
x,f,l,y=[torch.tensor(a,dtype=torch.float32) for a in (((u-mu)/sd)[...,None],(F-fm)/fs,(u[:,-3:]-sm)/ss,(np.log1p(Y)-mu)/sd)]
def loader(seed):
    return DataLoader(torch.tensor(np.flatnonzero(tr)),batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(seed))
def inputs(g,i,device):
    return x[i].to(device),(q if g=='M4-Q' else (l if g=='M4-S' else f))[i].to(device)
def strata():
    return {'all':va,'rising':va&(r>0)&(delta>=0),'slowing':va&(r>0)&(delta<0),'flat_falling':va&(r<=0),
          'low':va&(X[:,-1]<=np.array([q25[s] for s in S]))}

# Four consecutive log-counts; end point 0, curvature basis t^2/2.
tau=np.arange(-3.,1.)
H=np.column_stack([np.ones(4),tau,tau**2/2])
quad=u[:,-4:] @ np.linalg.pinv(H).T
assert np.allclose(quad[:,2],delta,atol=1e-12,rtol=0)
qm,qs=scale(quad)
q=torch.tensor((quad-qm)/qs,dtype=torch.float32)
assert np.count_nonzero((r[va]>0)&(delta[va]<0))==89
