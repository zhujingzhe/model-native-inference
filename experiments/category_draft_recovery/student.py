"""Differentiable BF16 draft; original optimized teacher lives in another process."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, DynamicCache
from pilot_common import MODEL, SOURCE, SEED


class LoRALinear(nn.Module):
    def __init__(self, weight, rank=16, alpha=32):
        super().__init__()
        self.register_buffer('weight', weight.contiguous())
        self.a=nn.Parameter(torch.empty(rank,weight.shape[1],device=weight.device,dtype=torch.float32))
        self.b=nn.Parameter(torch.zeros(weight.shape[0],rank,device=weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        self.scale=alpha/rank

    def forward(self,x):
        update=F.linear(F.linear(x.float(),self.a),self.b)*self.scale
        return F.linear(x,self.weight)+update.to(x.dtype)

    @torch.no_grad()
    def merged(self):
        return (self.weight.float()+self.scale*(self.b@self.a)).to(self.weight.dtype)


def build(domain,mask,seed=SEED):
    torch.manual_seed(seed);torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map='cuda:0',attn_implementation='sdpa',local_files_only=True).eval()
    model.requires_grad_(False)
    plans=torch.load(SOURCE/'masks/plans.pt',map_location='cpu',weights_only=True)
    plan=plans['75:global' if mask=='global' else f'75:category:{domain}']
    assert plan['counts']==[9216]*30+[12288]*6
    # Reset RNG after loading, so paired groups have identical LoRA initialization.
    torch.manual_seed(seed)
    for i,layer in enumerate(model.model.layers[:30]):
        ids=plan['channels'][i].cuda();m=layer.mlp
        for name in ('gate_proj','up_proj','down_proj'):
            w=getattr(m,name).weight.detach()
            w=w[:,ids] if name=='down_proj' else w[ids]
            setattr(m,name,LoRALinear(w))
    params=[p for p in model.parameters() if p.requires_grad]
    assert len(params)==180
    assert all(p.dtype==torch.float32 for p in params)
    torch.cuda.empty_cache()
    return model,plan,params


def window_logits(model,record,anchor):
    """Only target KV before the window; all four new positions use draft K/V."""
    length=record['prefix_base']+anchor
    cache=DynamicCache(config=model.config)
    for layer,(keys,values) in zip(cache.layers,record['kv']):
        k=keys[:,:,:length].cuda().contiguous();v=values[:,:,:length].cuda().contiguous()
        layer.lazy_initialization(k,v);layer.keys=k;layer.values=v
    assert cache.get_seq_length()==length
    ids=torch.tensor([record['tokens'][anchor:anchor+4]],device='cuda')
    assert ids.shape==(1,4)
    out=model(input_ids=ids,past_key_values=cache,use_cache=True,
        position_ids=torch.arange(length,length+4,device='cuda')[None])
    assert cache.get_seq_length()==length+4
    return out.logits[0],record['logits'][anchor:anchor+4].cuda()


def kl_loss(student,teacher):
    return F.kl_div(F.log_softmax(student.float(),dim=-1),
        F.log_softmax(teacher.float(),dim=-1),log_target=True,reduction='batchmean')


@torch.no_grad()
def export(model,plan,out,metadata):
    """Save merged matrices and actual W8 payload. Never reconstruct trained weights from MODEL."""
    from quant_draft import pack
    from pilot_common import save
    merged=[];packed=[];changes=[]
    for i,layer in enumerate(model.model.layers):
        m=layer.mlp;weights={}
        delta=0.;changed=0
        for name in ('gate_proj','up_proj','down_proj'):
            proj=getattr(m,name)
            w=proj.merged() if isinstance(proj,LoRALinear) else proj.weight
            if isinstance(proj,LoRALinear):
                delta+=float((w.float()-proj.weight.float()).square().sum())
                changed+=int((w!=proj.weight).sum())
            weights[name]=w.cpu()
        g=torch.cat([weights['gate_proj'],weights['up_proj']],0)[None].cuda()
        d=weights['down_proj'][None].cuda().contiguous()
        item=pack(g,d,8)
        packed.append({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in item.items()})
        merged.append(weights);changes.append(dict(layer=i,changed_bf16_elements=changed,delta_squared=delta))
    assert all(r['changed_bf16_elements']>0 for r in changes[:30])
    assert all(r['changed_bf16_elements']==0 for r in changes[30:])
    artifact=dict(metadata=metadata,plan=plan,layers=merged)
    torch.save(artifact,out/'merged_bf16.pt')
    torch.save(dict(metadata=metadata,plan=plan,layers=packed),out/'packed_w8.pt')
    # Exercise the real serialized interface, not an in-memory alias.
    reload=torch.load(out/'packed_w8.pt',map_location='cpu',weights_only=True)
    for a,b in zip(packed,reload['layers']):
        for key in a:
            assert torch.equal(a[key],b[key]) if isinstance(a[key],torch.Tensor) else a[key]==b[key]
    save(out/'export_checks.json',dict(layers=changes,serialized_payload_equal=True,
        packed_bytes=sum(t.numel()*t.element_size() for r in packed for t in r.values() if isinstance(t,torch.Tensor)),
        source='trained merged matrices, not slices of original MODEL'))


def load_packed(h,path,name,expected_domain=None):
    """Only the draft bank changes; target parameters are never assigned or modified."""
    artifact=torch.load(path,map_location='cpu',weights_only=True)
    assert artifact['metadata']['steps']==128
    if expected_domain:assert artifact['metadata']['domain']==expected_domain
    assert len(artifact['layers'])==36 and artifact['plan']['counts']==[9216]*30+[12288]*6
    h.neuron_bank[name]=[{k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in row.items()}
                         for row in artifact['layers']]
    return artifact['metadata']
