"""只复核已归档的开发期预测，不载入权重，不读取独立测试期。Python 3.10+ 与 NumPy。"""
from pathlib import Path
import csv
import hashlib
import numpy as np

root = Path(__file__).resolve().parent
out = root/'tables'
out.mkdir(exist_ok=True)
data = root/'validation.npz'
assert hashlib.sha256(data.read_bytes()).hexdigest() == 'a52c82ebf820679bdd8e8e78d6aebfcbe9956b1ae4fed05180a65aeb46cf2e6e'
with np.load(data, allow_pickle=False) as z:
    X,Y,S,T,tr,va = [z[k] for k in ('X','Y','S','T','tr','va')]
    P = {(str(k),int(j)):v for k,j,v in zip(z['names'],z['seeds'],z['pred'])}
assert X.shape==(1700,8) and tr.sum()==1180 and va.sum()==520 and (tr^va).all()
assert T[tr].max()==np.datetime64('2024-06-29') and T.max()==np.datetime64('2025-06-28')
assert len(set(zip(S,T)))==1700 and len(np.unique(S))==10
for state in np.unique(S):
    ids=np.where(S==state)[0]
    assert np.all(np.diff(T[ids])==np.timedelta64(7,'D'))
    assert np.array_equal(X[ids[1:],:-1],X[ids[:-1],1:])
    assert np.array_equal(X[ids[1:],-1],Y[ids[:-1]])
assert len(P)==81 and all(v.shape==(520,) and np.isfinite(v).all() and (v>=0).all() for v in P.values())
y,st,days,last=Y[va],S[va],T[va],X[va,-1]
weeks=np.unique(days)
U=np.log1p(X)
r=(U[:,-1]-U[:,-3])/2
dr=r-(U[:,-2]-U[:,-4])/2
tau=np.arange(-3.,1.)
H=np.column_stack([np.ones(4),tau,tau**2/2])
q=np.linalg.lstsq(H,U[:,-4:].T,rcond=None)[0].T
assert np.allclose(q[:,2],dr,atol=1e-12,rtol=0)
assert ((U[:,-1]+r)[va]<0).sum()==12
ph=np.where(r[va]<=0,'C',np.where(dr[va]<0,'B','A'))
assert np.array_equal(P['M0',0],last) and np.allclose(P['E',0],np.expm1(np.maximum(0,U[va,-1]+r[va])))
uy=np.log1p(Y)
inc=uy-U[:,-1]
print('训练期均值及标准差',uy[tr].mean(),uy[tr].std(),inc[tr].mean(),inc[tr].std())
for name,offset in [('Ridge-8',U[:,-1])]:
    center=U[tr].mean(0)
    Z=U[tr]-center
    b=(uy-offset)[tr]
    w=np.linalg.solve(Z.T@Z+np.eye(8),Z.T@(b-b.mean()))
    fitted=np.expm1((U[va]-center)@w+b.mean()+offset[va]).clip(min=0)
    assert np.allclose(fitted,P[name,0],atol=1e-7,rtol=0)
cap={s:X[tr&(S==s),-1].max() for s in np.unique(S)}
high=last>np.array([cap[s] for s in st])
assert high.sum()==80 and len(np.unique(days[high]))==13
allrows=np.ones(len(y),dtype=bool)
groups=[allrows,high,~high]+[ph==p for p in 'ABC']
assert [g.sum() for g in groups]==[520,80,440,137,89,294]
def write(name,headers,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(headers.split())
        writer.writerows(rows)
def errors(m,n=3):
    seeds=[0] if (m,0) in P else range(42,42+n)
    return np.stack([P[m,i]-y for i in seeds])
def dif(m,b,n):
    return abs(errors(m,n))-abs(errors(b,n))
def aggregate(d):
    return [d[:,g].mean() for g in groups]
def metrics(e):
    a=abs(e)
    return [len(e),a.mean(),a.mean(1).std(ddof=1) if len(e)>1 else '',
            np.sqrt((e**2).mean(1)).mean(),*aggregate(a)[3:],e.mean(),
            *aggregate(a)[1:3],e[:,high].mean(),e[:,~high].mean()]
models=list(dict.fromkeys(m for m,j in P))
cols='模型 评分次数 MAE SD RMSE A B C Bias 超阈值MAE 其余MAE 超阈值Bias 其余Bias'
rows=[[m,*metrics(errors(m))] for m in models]
assert models==['M0', 'E', 'Ridge-8', 'M1', 'M2', 'M2-Q', 'M1-D', 'M2-D', 'M2-Q-D', 'M3', 'M4', 'M4-Q', 'M3-D', 'M4-D', 'M4-Q-D']
assert set(P)=={(m,k) for m in models for k in ([0] if m in models[:3] else range(42,52 if m in models[3:9] else 45))}
write('01_models',cols,rows)
write('02_ten',cols,[[m,*metrics(errors(m,10))] for m in models if (m,51) in P])
write('03_seeds','模型 种子 MAE RMSE Bias',[[m,j,abs(p-y).mean(),np.sqrt(((p-y)**2).mean()),(p-y).mean()] for (m,j),p in P.items()])
write('04_states','州编号 阈值 超阈值个数 A B C 全期M1增量减水平 全期M2减M1 全期M2D减M1D',
      [[s,cap[s],(high&(st==s)).sum(),*[(high&(st==s)&(ph==p)).sum() for p in 'ABC'],
        *[dif(a,b,10)[:,st==s].mean() for a,b in [('M1-D','M1'),('M2','M1'),('M2-D','M1-D')]]] for s in sorted(cap)])
write('05_windows','州编号 目标周 末周人数 实测人数 阈值 超阈值 阶段 增长率 增速变化 指数外推 M1D种子42 M2D种子42',
      zip(st,days,last,y,[cap[s] for s in st],high,ph,r[va],dr[va],P['E',0],P['M1-D',42],P['M2-D',42]))
pairs=[]
drop=[]
byseed=[]
for n in [3,10]:
    match=[('M4', 'M3'), ('M4-D', 'M3-D'), ('M2', 'M1'), ('M2-D', 'M1-D'), ('M1-D', 'M1'), ('M2-D', 'M2'), ('M2-Q-D', 'M2-Q'), ('M3-D', 'M3'), ('M4-D', 'M4'), ('M4-Q-D', 'M4-Q'), ('M2', 'M2-Q'), ('M2-D', 'M2-Q-D'), ('M4', 'M4-Q'), ('M4-D', 'M4-Q-D'), ('M2-D', 'Ridge-8')]
    if n==10:
        match=[(a,b) for a,b in match if (a,51) in P]
    contrasts={m+' 减 '+b:dif(m,b,n) for m,b in match}
    contrasts['GRU J']=dif('M2-D','M1-D',n)-dif('M2','M1',n)
    if n==3:
        contrasts['Qwen J']=dif('M4-D','M3-D',n)-dif('M4','M3',n)
        assert len(contrasts)==17
    for label,d in contrasts.items():
        w=np.array([d[:,days==t].mean() for t in weeks])
        region=np.array([d[:,st==s].mean() for s in np.unique(st)])
        leave=(w.sum()-np.convolve(w,np.ones(4),mode='valid'))/48
        feb=leave[list(weeks).index(np.datetime64('2025-02-01'))]
        pairs.append([label,n,*aggregate(d),(d.mean(1)<0).sum(),(region<0).sum(),(w<0).sum(),
                      leave.min(),leave.max(),feb,d[:,high].sum()/d.sum()])
        drop.extend([label,n,a,b,v] for a,b,v in zip(weeks,weeks[3:],leave))
        byseed.extend([label,n,42+i,*aggregate(g[None,:])] for i,g in enumerate(d))
write('06_pairs','前减后 种子数 全期 超阈值 其余 A B C 负差种子数 负差州数 负差周数 暂去最小 暂去最大 暂去二月 超阈值净贡献比例',pairs)
write('07_drop4','前减后 种子数 首周 末周 余下48周差值',drop)
write('08_by_seed','前减后 种子数 种子 全期 超阈值 其余 A B C',byseed)
stage=[]
for m in models:
    e=errors(m)
    for p in 'ABC':
        a=e[:,ph==p]
        stage.append([m,p,len(e),a.shape[1],(a>0).mean(),a.clip(min=0).mean(),
                      (-a).clip(min=0).mean(),abs(a).mean(),a.mean()])
write('09_direction','模型 阶段 评分次数 州周数 高估比例 平均高估量 平均低估量 MAE Bias',stage)
logs=[]
for n in [3,10]:
    for scale,fn in [('人数',np.asarray),('对数',np.log1p)]:
        def loss(m):
            return abs(fn(np.stack([P[m,j] for j in range(42,42+n)]))-fn(y))
        d=loss('M1-D')-loss('M1')
        ratio=d[:,high].sum()/d.sum()
        logs.append(['M1-D 减 M1',n,scale,*aggregate(d)[:3],ratio])
assert np.allclose([row[-1] for row in logs[-2:]],[.920905,.641442],atol=.00001)
write('10_scales','前减后 种子数 尺度 全期 超阈值 其余 超阈值净贡献比例',logs)
print('已复算 15 组，81 个组合，共 42,120 条验证预测。已更新十张验证表。',out)
