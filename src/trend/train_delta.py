"""GRU next log increment, with training-only target scaling and a fixed-scale control."""
import argparse,json,time,hashlib
from data import *
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert hashlib.sha256((root/'dev.npz').read_bytes()).hexdigest()==json.loads((root/'qwen/protocol.json').read_text(encoding='utf8'))['dev_sha256']
b=np.log1p(Y)-u[:,-1]
bm,bs=scale(b)
z_delta=torch.tensor((b-bm)/bs,dtype=torch.float32)
z_res=torch.tensor(b/sd,dtype=torch.float32)
targets={'D':z_delta,'R':z_res}
def decode(z,kind,idx):
    inc=np.asarray(z,dtype=np.float64)*(bs if kind=='D' else sd)+(bm if kind=='D' else 0.)
    return np.maximum(0.,np.expm1(u[idx,-1]+inc))
def design(base):
    return ('M1' if base=='M1' else 'M2'),(q if base=='M2-Q' else f)
def fit(seed,base,kind,dest):
    label=base if kind=='level' else base+'-'+kind
    group,features=design(base)
    fit_y=y if kind=='level' else targets[kind]
    net=Forecast(group,seed,96)
    init=hashlib.sha256(b''.join(v.numpy().tobytes() for v in net.state_dict().values())).hexdigest()
    optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
    train=loader(seed)
    best=np.inf
    hist=[]
    path=dest/f'{label}_{seed}'
    @torch.no_grad()
    def forecast():
        net.eval()
        z=torch.cat([net.predict(net.encode(x[ix],features[ix])) for ix in torch.tensor(np.flatnonzero(va)).split(144)])
        return undo(z.numpy()) if kind=='level' else decode(z.numpy(),kind,va)
    start=time.monotonic()
    for epoch in range(1,31):
        net.train()
        total=0.
        for ix in train:
            optimizer.zero_grad(set_to_none=True)
            output=net.predict(net.encode(x[ix],features[ix]))
            loss=nn.functional.huber_loss(output,fit_y[ix],delta=1.)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total+=float(loss.detach())*len(ix)
        p=forecast()
        assert np.isfinite(p).all()
        metrics=score(p)
        hist.append(dict(epoch=epoch,huber=total/1180,**metrics))
        if metrics['mae']<best:
            best=metrics['mae']
            chosen=epoch
            torch.save(net.state_dict(),path.with_suffix('.pt'))
            np.save(path.with_suffix('.npy'),p)
        if epoch-chosen>=5:break
    net.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True))
    re=forecast()
    ref=np.load(path.with_suffix('.npy'))
    gap=float(abs(re-ref).max())
    assert gap<1e-5 and abs(best-score(ref)['mae'])<1e-8
    row=dict(model=label,seed=seed,epochs=epoch,best_epoch=chosen,reload_gap=gap,init=init,history=hist,seconds=time.monotonic()-start,**score(ref))
    path.with_suffix('.json').write_text(json.dumps(row,indent=2))
    print(label,seed,chosen,epoch,round(best,4),round(row['seconds'],1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=root/'delta')
    ap.add_argument('--seeds',nargs='+',type=int,default=list(range(42,52)))
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for kind in targets:
        assert np.allclose(decode(targets[kind].numpy(),kind,slice(None)),Y,rtol=1e-5,atol=1e-5)
    np.savez(a.out/'scalers.npz',mu=mu,sd=sd,b_mean=bm,b_sd=bs,f_mean=fm,f_sd=fs,q_mean=qm,q_sd=qs)
    cfg=dict(seeds=a.seeds,x_scaling='original level mean and SD',b_mean=float(bm),b_sd=float(bs),
             D='(b-b_mean)/b_sd',R='b/sd',sd=float(sd),target='b=log1p(Y)-log1p(last)',optimizer='AdamW',lr=.0003,weight_decay=.01,
             batch=16,delta=1.,clip=1.,patience=5,epochs=30,selection='minimum validation MAE in counts',torch=str(torch.__version__))
    (a.out/'protocol.json').write_text(json.dumps(cfg,indent=2))
    for seed in a.seeds:
        for kind in targets:
            for base in ['M1','M2','M2-Q']:
                fit(seed,base,kind,a.out)
