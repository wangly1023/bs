"""Recompute predictions from saved trainable weights and the pinned frozen Qwen backbone."""
from data import *
import json
out=root/'results'
dev='cuda'
core,prompt,ids=load_model(root/'backbone',dev)
jobs=[]
for seed in SEEDS:
    for g in GROUPS:
        name=f'{g}_{seed}'
        model=Forecast(g,seed)
        model.load_state_dict(torch.load(out/(name+'.pt'),weights_only=True,map_location='cpu'))
        jobs.append((name,model.to(dev).eval()))
pred={name:[] for name,_ in jobs}
with torch.no_grad():
    for i in torch.tensor(np.flatnonzero(va)).split(16):
        codes=torch.cat([m.encode(*inputs(m.g,i,dev)) for _,m in jobs])
        h=forward_core(core,prompt,nn.functional.pad(codes,(0,0,0,145-len(codes))))
        for (name,m),v in zip(jobs,h.split(len(i))):
            pred[name].append(m.predict(v).cpu().numpy())
for name,values in pred.items():
    p=undo(np.concatenate(values))
    diff=np.max(abs(p-np.load(out/(name+'.npy'))))
    print(name,score(p),'max gap',diff)
    assert diff<0.01
