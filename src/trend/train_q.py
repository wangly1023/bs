from data import *
import os,time,json,sys,argparse,hashlib
from datetime import datetime,timezone

def checkpoint(path,data):
    temp=path.with_suffix('.tmp')
    torch.save(data,temp)
    os.replace(temp,path)

def save_json(path,data):
    tmp=path.with_suffix('.temp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)

def gradient(net):
    norms={}
    for name,layer in net.named_children():
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
        norms[name]=sum(float((p.grad**2).sum()) for p in layer.parameters())**.5
        assert norms[name]>0
    return norms

def main(a):
    started=time.monotonic()
    dev=torch.device(a.device)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    out=Path(a.out).resolve()
    out.mkdir(exist_ok=True,parents=True)
    dim=96
    core=prompt=None
    cfg={'torch':str(torch.__version__),'device':str(dev),'dev_sha256':hashlib.sha256((root/'dev.npz').read_bytes()).hexdigest(),
         'seeds':SEEDS,'lr':.0003,'batch':16,'epochs':30,'patience':5,'weight_decay':.01,'clip':1.,'delta':1.,
         'created':datetime.now(timezone.utc).isoformat(),'thresholds':q25,'threads':a.threads}
    if a.backbone:
        import transformers
        path=Path(a.backbone).resolve()
        original=json.loads((root/'qwen/protocol.json').read_text(encoding='utf8'))
        assert cfg['dev_sha256']==original['dev_sha256']
        for line in (root/'qwen/sha256.txt').read_text().splitlines():
            sha,fn=line.split()
            with (path/Path(fn).name).open('rb') as fp:
                assert hashlib.file_digest(fp,'sha256').hexdigest()==sha
        print('verified data and weights',flush=True)
        core,prompt,ids=load_model(path,dev)
        dim=core.config.hidden_size
        assert dim==2048 and core.config.num_hidden_layers==28 and not core.training
        assert not any(p.requires_grad for p in core.parameters())
        groups=('M4-Q',)
        assert ids.tolist()==original['ids']
        cfg.update(auxiliary='OLS [a,b,c], t=-3..0, [1,t,t^2/2]',curvature_max_error=float(np.max(abs(quad[:,2]-delta))))
        cfg.update(model='Qwen/Qwen3-1.7B',prompt=PROMPT,ids=ids.tolist(),dim=dim,
                   dtype=str(prompt.dtype),transformers=transformers.__version__,params=sum(p.numel() for p in core.parameters()),
                   packing='isolated last positions with identical rotary indices and causal 4D masks')
        for name in ['config.json','tokenizer_config.json','model.safetensors.index.json']:
            (out/name).write_bytes((path/name).read_bytes())
    else:
        raise ValueError('Specify --backbone')
    cfg['groups']=groups
    results={}
    jobs={}
    def build(g,s):
        net=Forecast(g,s,dim).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
        return dict(g=g,s=s,net=net,opt=opt,loader=loader(s),hist=[],best=float('inf'),wait=0,best_epoch=0)
    def reset():
        jobs.clear()
        for s in SEEDS:
            for g in groups:
                jobs[g+'_'+str(s)]=build(g,s)
            base=jobs[groups[0]+'_'+str(s)]['net'].state_dict()
            for g in groups[1:]:
                other=jobs[g+'_'+str(s)]['net'].state_dict()
                assert all(torch.equal(other[k],v) for k,v in base.items())
    reset()
    for s in SEEDS:
        init=Forecast('M4',s,dim).to(dev).state_dict()
        assert all(torch.equal(t,init[k]) for k,t in jobs[f'M4-Q_{s}']['net'].state_dict().items())
    cfg['trainable']={d['g']:sum(p.numel() for p in d['net'].parameters()) for d in jobs.values()}
    cfg['shared_init_checked']=True
    save_json(out/'protocol.json',cfg)
    np.savez(out/'scalers.npz',mu=mu,sigma=sd,f_mu=fm,f_sd=fs,q_mu=qm,q_sd=qs)
    def predict(items,indices):
        inp=[d['net'].encode(*inputs(d['g'],i,dev)) for d,i in zip(items,indices)]
        if core is not None:
            h=forward_core(core,prompt,torch.cat(inp))
            inp=h.split([len(i) for i in indices])
        return [d['net'].predict(v) for d,v in zip(items,inp)]
    def step(items,indices,check=False):
        for d in items:d['opt'].zero_grad(set_to_none=True)
        ps=predict(items,indices)
        losses=[nn.functional.huber_loss(p,y[i].to(dev),delta=1.) for p,i in zip(ps,indices)]
        total=torch.stack(losses).sum()
        if not torch.isfinite(total):raise ValueError('nonfinite training loss')
        total.backward()
        for d in items:
            if check:d['grad']=gradient(d['net'])
            nn.utils.clip_grad_norm_(d['net'].parameters(),1.,error_if_nonfinite=True)
            d['opt'].step()
        if check and core is not None:
            assert all(p.grad is None for p in core.parameters())
        return [float(v.detach()) for v in losses]
    if core is not None:
        # Independent, conventional 18-position sequences with the same causal 4D mask.
        testnet=jobs['M4-Q_42']['net']
        example=torch.tensor(np.flatnonzero(tr)[:16])
        e=testnet.encode(*inputs('M4-Q',example,dev)).detach().requires_grad_(True)
        def comp(pack):
            z=testnet.predict(forward_core(core,prompt,e,pack))
            dz=torch.autograd.grad(z[:2].sum(),e)[0]
            return z.detach(),dz
        ref,dref=comp(False)
        fast,dfast=comp(True)
        audit={'max_abs_output_gap':float((ref-fast).abs().max()),'max_abs_gradient_gap':float((dref-dfast).abs().max()),'cross_sample_grad':float(dfast[2:].abs().max())}
        print('attention audit',audit,flush=True)
        assert audit['cross_sample_grad']==0 and audit['max_abs_output_gap']<0.002 and audit['max_abs_gradient_gap']<0.002
        save_json(out/'mask_check.json',audit)
    latest=out/'resume.pt'
    start=1
    prior_time=0.
    if latest.exists():
        prev=torch.load(latest,map_location='cpu',weights_only=True)
        assert prev['data']==cfg['dev_sha256'] and tuple(prev['groups'])==groups
        for key,v in prev['jobs'].items():
            d=jobs[key]
            d['net'].load_state_dict(v['model'])
            d['opt'].load_state_dict(v['optim'])
            d['loader'].generator.set_state(v['loader_state'])
            for k in ('hist','best','wait','best_epoch','grad'):d[k]=v[k]
        start=prev['epoch']+1
        prior_time=prev['elapsed']
    else:
        items=[jobs[g+'_42'] for g in groups]
        check_idx=next(iter(loader(42)))
        probe=[]
        for i in range(24):
            probe.append(step(items,[check_idx]*len(items),check=(i==0)))
        with torch.no_grad():
            probe.append([float(nn.functional.huber_loss(p,y[check_idx].to(dev))) for p in predict(items,[check_idx]*len(items))])
        check={'groups':groups,'rows':check_idx.tolist(),'losses':probe,'gradients':[d['grad'] for d in items],
               'frozen_no_grad':None if core is None else all(p.grad is None and not p.requires_grad for p in core.parameters())}
        save_json(out/'overfit16.json',check)
        print('16-row Huber',probe[0],probe[-1],flush=True)
        assert (np.min(probe[-5:],axis=0)<np.asarray(probe[0])).all()
        reset()
    epoch_start=time.monotonic()
    val_idx=torch.tensor(np.flatnonzero(va))
    for epoch in range(start,31):
        keys=[k for k,d in jobs.items() if d['wait']<5]
        if not keys:break
        items=[jobs[k] for k in keys]
        for d in items:d['net'].train()
        iters=[iter(d['loader']) for d in items]
        totals=np.zeros(len(items))
        for j,batches in enumerate(zip(*iters)):
            if j==0:
                for i,d in enumerate(items):
                    for ii in range(i):
                        if d['s']==items[ii]['s']:assert torch.equal(batches[i],batches[ii])
            totals+=np.array(step(items,batches,check=(epoch==1 and j==0)))*len(batches[0])
            if (j+1)%25==0:print('step',epoch,j+1,round(time.monotonic()-epoch_start,1),flush=True)
        for d in items:d['net'].eval()
        batch_val=min(160,max(16,288//len(items)))
        with torch.no_grad():
            vals=[predict(items,[v]*len(items)) for v in val_idx.split(batch_val)]
        for key,d,loss,p in zip(keys,items,totals/tr.sum(),zip(*vals)):
            pred=undo(torch.cat(p).cpu().numpy())
            assert len(pred)==520 and np.isfinite(pred).all()
            metrics=score(pred)
            d['hist'].append(dict(epoch=epoch,train_loss=loss,**metrics))
            if metrics['mae']<d['best']:
                d.update(best=metrics['mae'],best_epoch=epoch,wait=0)
                checkpoint(out/(key+'.pt'),{k:v.detach().cpu() for k,v in d['net'].state_dict().items()})
                np.save(out/(key+'.npy'),pred)
            else:d['wait']+=1
        elapsed=prior_time+time.monotonic()-started
        snap={}
        for key,d in jobs.items():
            snap[key]=dict(model=d['net'].state_dict(),optim=d['opt'].state_dict(),loader_state=d['loader'].generator.get_state(),
                           **{k:d[k] for k in ('hist','best','wait','best_epoch','grad')})
        checkpoint(latest,{'groups':groups,'jobs':snap,'data':cfg['dev_sha256'],'epoch':epoch,'elapsed':elapsed})
        summary={k:{k2:d[k2] for k2 in ('hist','best','wait','best_epoch','grad')} for k,d in jobs.items()}
        save_json(out/'history.json',summary)
        print('epoch',epoch,round(time.monotonic()-epoch_start,1),'sec',[(k,round(d['best'],2),d['wait']) for k,d in jobs.items()],flush=True)
        epoch_start=time.monotonic()
    # Verify all saved checkpoints on the same validation keys.
    for key,d in jobs.items():
        d['net'].load_state_dict(torch.load(out/(key+'.pt'),map_location=dev,weights_only=True))
        d['net'].eval()
    with torch.no_grad():
        vals=[predict(list(jobs.values()),[v]*len(jobs)) for v in val_idx.split(32)]
    for key,p in zip(jobs,zip(*vals)):
        z=undo(torch.cat(p).cpu().numpy())
        ref=np.load(out/(key+'.npy'))
        results[key]=dict(**score(ref),best_epoch=jobs[key]['best_epoch'],epochs=len(jobs[key]['hist']),reload_max_gap=float(abs(z-ref).max()),reload_mae=score(z)['mae'])
    assert all(abs(z['reload_mae']-z['mae'])<0.02 and z['reload_max_gap']<1 for z in results.values())
    save_json(out/'finished.json',dict(results=results,elapsed=prior_time+time.monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated() if dev.type=='cuda' else None))
    print('finished',results,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--backbone')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--out',required=True)
    main(parser.parse_args())

