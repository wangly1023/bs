from pathlib import Path
import torch,numpy as np
from torch import nn
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
from torch.utils.data import TensorDataset,DataLoader
root=Path(__file__).resolve().parent
PROMPT='根据过去八周的流感新增住院情况，预测下一周新增住院人数。'
GROUPS=('M3-D','M4-D','M4-Q-D')
SEEDS=(42,43,44)
def load_model(path,device):
    import hashlib,json
    from transformers import Qwen3Config,Qwen3Model
    from safetensors.torch import load_file
    cfg=json.loads((root/'backbone/protocol.json').read_text(encoding='utf8'))
    assert cfg['prompt']==PROMPT
    fname='model-00001-of-00002.safetensors'
    fp=Path(path)/fname
    if not fp.exists():
        import os
        fp=Path(os.getenv("QWEN_DIR", str(root.parent.parent / 'Qwen3-1.7B')))/fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing {fname}. Set QWEN_DIR or run python src/level/get_weights.py Qwen3-1.7B from the repository root.")
    assert fp.stat().st_size==3441185608
    with fp.open('rb') as file:
        assert hashlib.file_digest(file,'sha256').hexdigest()=='169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5'
    config=Qwen3Config.from_pretrained(root/'backbone',local_files_only=True)
    config._attn_implementation='sdpa'
    with torch.device('meta'):
        model=Qwen3Model(config)
    state={k.removeprefix('model.'):v for k,v in load_file(str(fp)).items()}
    model.load_state_dict(state,strict=True,assign=True)
    # Rebuild nonpersistent rotary buffers outside meta.
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    model.rotary_emb=Qwen3RotaryEmbedding(config=config)
    model=model.eval().requires_grad_(False).to(device=device,dtype=torch.bfloat16)
    ids=torch.tensor(cfg['ids'],device=device)
    return model,model.get_input_embeddings()(ids),ids
class Forecast(nn.Module):
    def __init__(self,g,seed,dim=2048):
        super().__init__()
        torch.manual_seed(seed)
        self.g=g
        self.gru=nn.GRU(1,64,batch_first=True)
        if g in GROUPS:
            self.project=nn.Linear(96,dim)
        else: dim=96
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,1))
        self.aux=None if g in ('M3-D',) else nn.Sequential(nn.Linear(3,16),nn.ReLU(),nn.Linear(16,32))
    def encode(self,x,f):
        z=self.gru(x)[1][-1]
        h=z.new_zeros(len(z),32) if self.aux is None else self.aux(f)
        v=torch.cat((z,h),-1)
        return self.project(v) if self.g in GROUPS else v
    def predict(self,h):
        return self.head(h.float()).flatten()

def forward_core(core,prompt,tokens,pack=True):
    # One causal prompt, isolated final positions, identical position ids.
    # Recompute all layers, without past_key_values or numerical embedding caches.
    n,p=tokens.size(0),prompt.size(1)
    dev=prompt.device
    tokens=tokens.to(prompt.dtype)
    if not pack:
        v=torch.cat((prompt.expand(n,-1,-1),tokens[:,None]),1)
        mask=torch.full((p+1,p+1),float("-inf"),device=dev,dtype=v.dtype).triu_(diagonal=1)[None,None]
        return core(inputs_embeds=v,attention_mask=mask,use_cache=False).last_hidden_state[:,-1]
    v=torch.cat((prompt,tokens[None]),1)
    pos=torch.arange(p+n,device=dev).clamp(max=p).unsqueeze(0)
    mask=torch.full((p+n,p+n),float('-inf'),dtype=v.dtype,device=dev)
    mask[:p,:p].triu_(diagonal=1)
    mask[p:,:p]=0
    mask[p:,p:].fill_diagonal_(0)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if 'w2sep' not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS['w2sep']=separated_attention
    for b in core.layers:b.self_attn.prompt_len=p
    original=core.config._attn_implementation
    core.config._attn_implementation='w2sep'
    try:
        return core(inputs_embeds=v,attention_mask=mask[None,None],position_ids=pos,use_cache=False).last_hidden_state[0,p:]
    finally:
        core.config._attn_implementation=original

def separated_attention(module,query,key,value,attention_mask,scaling,**kwargs):
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv
    p=module.prompt_len
    n=query.size(2)-p
    assert n>0 and query.size(0)==1 and not module.training
    sdpa=nn.functional.scaled_dot_product_attention
    key=repeat_kv(key,module.num_key_value_groups)
    value=repeat_kv(value,module.num_key_value_groups)
    # Shared prompt is causal, every query has its own 18 keys. Never mix rows.
    def expand(w):
        return torch.cat([w[:,:,:p].expand(n,-1,-1,-1),w[:,:,p:].transpose(0,2)],dim=2)
    causal=torch.full((p+1,p+1),float('-inf'),device=query.device,dtype=query.dtype).triu_(diagonal=1)
    z=sdpa(expand(query),expand(key),expand(value),attn_mask=causal[None,None],scale=scaling)
    return torch.cat([z[:1,:,:p],z[:,:,p:].transpose(0,2)],2).transpose(1,2).contiguous(),None
