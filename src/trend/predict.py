"""Independent inference and verification using archived input normalization."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np,torch
from model import root, Forecast, load_model,forward_core

def read_npz(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def features(raw):
    u=np.log1p(raw)
    t=np.arange(-3.,1.)
    H=np.column_stack([np.ones(4),t,t*t/2])
    Q=np.linalg.lstsq(H,u[:,-4:].T,rcond=None)[0].T
    r=(u[:,-1]-u[:,-3])/2
    dr=r-(u[:,-2]-u[:,-4])/2
    assert np.allclose(dr,Q[:,2])
    F=np.column_stack([r,dr,np.maximum(0,u[:,-1]+r)])
    return u,F,Q
class Inference:
    def __init__(self,backbone=None):
        self.d=read_npz(root/'delta/scalers.npz')
        self.core=None
        if backbone is not None:
            for line in (root/'qwen/sha256.txt').read_text().splitlines():
                sha,name=line.split()
                with (Path(backbone)/Path(name).name).open('rb') as h:
                    assert hashlib.file_digest(h,'sha256').hexdigest()==sha
            self.core,self.prompt,ids=load_model(backbone,torch.device('cpu'))
            self.q=read_npz(root/'M4Q/scalers.npz')
            assert ids.tolist()==json.loads((root/'M4Q/protocol.json').read_text(encoding='utf8'))['ids']
            assert np.allclose(self.q['q_mu'],self.d['q_mean']) and np.allclose(self.q['q_sd'],self.d['q_sd'])
    @torch.no_grad()
    def predict(self,model,seed,counts,packed=False):
        raw=np.asarray(counts,dtype=np.float64).reshape(-1,8)
        assert np.isfinite(raw).all() and (raw>=0).all()
        u,F,Q=features(raw)
        isq=model=='M4-Q'
        if isq:
            assert self.core is not None and seed in [42,43,44]
            cls='M4-Q'
            folder=root/'M4Q'
        else:
            base,kind=model.rsplit('-',1)
            assert base in ['M1','M2','M2-Q'] and kind in ['D','R'] and seed in range(42,52)
            cls='M1' if base=='M1' else 'M2'
            folder=root/'delta'
        net=Forecast(cls,seed)
        net.load_state_dict(torch.load(folder/f'{model}_{seed}.pt',map_location='cpu',weights_only=True))
        net.eval()
        s=self.d
        x=torch.tensor(((u-s['mu'])/s['sd'])[...,None],dtype=torch.float32)
        z=(Q-s['q_mean'])/s['q_sd'] if isq or base=='M2-Q' else (F-s['f_mean'])/s['f_sd']
        a=torch.tensor(z,dtype=torch.float32)
        ys=[]
        for i in range(0,len(a),32 if isq else 144):
            h=net.encode(x[i:i+(32 if isq else 144)],a[i:i+(32 if isq else 144)])
            if isq:h=forward_core(self.core,self.prompt,h,pack=packed)
            ys.append(net.predict(h))
        val=torch.cat(ys).numpy().astype(np.float64)
        if isq:log=val*s['sd']+s['mu']
        elif kind=='D':log=u[:,-1]+val*s['b_sd']+s['b_mean']
        else:log=u[:,-1]+val*s['sd']
        return np.maximum(0,np.expm1(log))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--backbone',type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--model',default='M1-D')
    p.add_argument("--report", type=Path, default=None, help="Write cross-version discrepancies without changing archived logs")
    p.add_argument('--threads',type=int,default=8)
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--counts',type=float,nargs=8)
    a.add_argument('--verify',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    api=Inference(args.backbone)
    if args.counts:
        print(float(api.predict(args.model,args.seed,args.counts)[0]))
    else:
        data=read_npz(root/'dev.npz')
        assert data['T'].max()<=np.datetime64('2025-06-28')
        scores={}
        for sub in ('delta','M4Q'):
            if sub=='M4Q':
                if api.core is None: continue
                torch.set_num_threads(args.threads)
            for file in sorted((root/sub).glob('*.npy')):
                model,seed=file.stem.rsplit('_',1)
                x=data['X'][data['va']]
                pred=api.predict(model,int(seed),x,packed=True)
                stored=np.load(file)
                scores[file.stem]=dict(max_gap=float(abs(pred-stored).max()),mae=float(abs(pred-data['Y'][data['va']]).mean()))
                if args.report is None:
                    assert scores[file.stem]['max_gap']<(.1 if sub=='M4Q' else 1e-4)
                if sub=='M4Q':
                    ix=np.linspace(0,519,16,dtype=int)
                    direct=api.predict(model,int(seed),x[ix],packed=False)
                    scores[file.stem]['direct_gap']=float(abs(direct-stored[ix]).max())
                    assert scores[file.stem]['direct_gap']<.1
                print(file.stem,scores[file.stem],flush=True)
        assert len(scores)==(60 if args.backbone is None else 63)
        if args.report:
            args.report.write_text(json.dumps(scores,indent=2),encoding='utf8')
        print('Max absolute difference:',max(row['max_gap'] for row in scores.values()))
