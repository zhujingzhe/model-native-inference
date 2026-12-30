"""R04/R05/R06 bounded frozen interventions, full closed-loop controls."""
import argparse
import json
from pathlib import Path
import shutil
import time
import types

import torch

from neuron_mask_explore import install_channels
from probe import dump
from quant_draft import pack,quantize
from roadmap_affine import execute_affine
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata,setup_dense,summarize
from roadmap_r02 import plan


@torch.inference_mode()
def install_partial(h,cfg,layers=(6,18,29)):
    bank=list(h.neuron_bank['w75']);size=0
    for li in layers:
        ids=cfg['channels'][li].cuda();m=h.body.layers[li].mlp
        bank[li]=pack(torch.cat([m.gate_proj.weight[ids],m.up_proj.weight[ids]],0)[None].contiguous(),
            m.down_proj.weight[:,ids][None].contiguous(),8)
        size+=sum(t.numel()*t.element_size() for t in bank[li].values() if isinstance(t,torch.Tensor))
    h.neuron_bank[cfg['name']]=bank
    return size


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    for f in (__file__,'roadmap_long_common.py','roadmap_affine.py'):shutil.copy2(f,args.out/Path(f).name)
    dump(args.out/'design.json',dict(r04='Frozen 128 joint swaps vs independent reconstruction swaps in layers6/18/29; other layers identical',
        r05='Same53248 trainable parameters/layer fitted in actual mixed states; deploy ordinary down-LoRA rank4 folded then W8-requantized in3 layers; compare mixed-fit bias and no training. Rank6 input adapter failed local held-prompt MSE and is not expanded.',
        r06='2x2 full depth vs skipping entire decoder layers14/22; full W8 FFN width vs75% first30; last6 always full width',
        rationale_skip='Fixed nonadjacent interior layers declared before timing; not searched on development labels',
        controls='full AR, current w75 and R02, pure full-width W8, pure depth, combination; quantization/head/K2 identical',
        gates='>=2% D reduction and prompt CI>1 vs named primary; all candidates also must beat current w75 and R02 with CI>1. No products of independent gains.',
        primary=dict(r04='joint vs independent',r05='lora vs bias, not dominated by direct full-width widening',r06='depth75 vs best of w75/fullwidth/depth100'),
        data='32 development prompts, three interleaved repeats,64 ignoreEOS; sealed final test not opened'))
    h,sizes=setup_dense();full=plan('w100',[12288]*5,torch.ones(36,12288));sizes['packed_ffn_bytes']['w100']=install_channels(h,full)
    plans=torch.load(CAMPAIGN/'groups/plans.pt',map_location='cpu',weights_only=True)
    for cfg in plans:
        if cfg['name'] not in ('joint_swap','independent_swap'):continue
        sizes['packed_ffn_bytes'][cfg['name']]=install_partial(h,cfg)
    fits=torch.load(CAMPAIGN/'adapter_fit/fits.pt',map_location='cpu',weights_only=True)
    h.neuron_bank['lora']=list(h.neuron_bank['w75']);h.neuron_bank['bias']=h.neuron_bank['w75']
    extra=0
    for li,fitted in fits.items():
        m=h.body.layers[li].mlp;ids=fitted['channels'].cuda();cfg=fitted['lora']
        delta=cfg['v'].cuda().T@cfg['u'].cuda().T
        down=(m.down_proj.weight[:,ids].float()+delta).bfloat16()[None].contiguous()
        wd,sd=quantize(down,8);h.neuron_bank['lora'][li]=dict(h.neuron_bank['w75'][li],wd=wd,sd=sd)
        extra+=wd.numel()*wd.element_size()+sd.numel()*sd.element_size()
        bias=fitted['bias'].cuda().bfloat16();old=m.forward
        expert_ids=torch.zeros(1,1,device='cuda',dtype=torch.long);weights=torch.ones(1,1,device='cuda',dtype=torch.bfloat16)
        def forward(module,x,_old=old,_bias=bias,_li=li,_ids=expert_ids,_weights=weights):
            if h.action=='bias':return execute_affine(x.reshape(1,-1),_ids,_weights,h.neuron_bank['w75'][_li],bias=_bias).reshape_as(x)
            return _old(x)
        m.forward=types.MethodType(forward,m)
    sizes['packed_ffn_bytes']['lora_extra_down_only']=extra
    for action,base in [('depth75','w75'),('depth100','w100')]:h.neuron_bank[action]=h.neuron_bank[base]
    for li in (14,22):
        layer=h.body.layers[li];old=layer.forward
        def forward(module,*a,_old=old,**kw):
            if h.action in ('depth75','depth100'):return a[0] if a else kw['hidden_states']
            return _old(*a,**kw)
        layer.forward=types.MethodType(forward,layer)
    methods=dict(ar={},uniform75=dict(action='w75',k=2),r02=dict(action='r02',k=2),fullwidth=dict(action='w100',k=2),
        depth100=dict(action='depth100',k=2),depth75=dict(action='depth75',k=2),
        joint=dict(action='joint_swap',k=2),independent=dict(action='independent_swap',k=2),lora=dict(action='lora',k=2),bias=dict(action='bias',k=2))
    runner=CampaignRunner(h,.75,5,[2])
    for cfg in methods.values():
        if cfg:runner.capture(cfg['action'],1)
    data=json.loads((CAMPAIGN/'dataset.json').read_text());ids=h.ids(data['validation'][0]['prompt']);checks=[]
    for method in ('depth75','depth100','joint','lora','bias'):
        action=methods[method]['action'];runner.prefill(ids);prefix=ids.shape[1]
        original=[(l.keys[:,:,:prefix].clone(),l.values[:,:,:prefix].clone()) for l in runner.cache.layers]
        inputs=[runner.token.clone()]
        for _ in range(2):inputs.append(runner.replay(action,1).clone())
        assert all(torch.equal(k,l.keys[:,:,:prefix]) and torch.equal(v,l.values[:,:,:prefix]) for (k,v),l in zip(original,runner.cache.layers))
        runner.inputs[3].copy_(torch.cat(inputs,1));runner.start.fill_(prefix);logits=[]
        handle=h.model.lm_head.register_forward_hook(lambda m,a,y:logits.append(y.clone()));runner.forward('full',3)
        for l in runner.cache.layers:l.keys[:,:,prefix:].zero_();l.values[:,:,prefix:].zero_()
        runner.start.fill_(prefix);runner.forward('full',3);handle.remove()
        assert torch.equal(logits[0],logits[1]);checks.append(dict(method=method,prefix_immutable=True,cleared_future_logits_exact=True))
    dump(args.out/'state_checks.json',checks);dump(args.out/'metadata.json',dict(metadata(),**sizes));dump(args.out/'methods.json',methods)
    summary=evaluate(h,runner,data['validation'],methods,args.out)
    records=[json.loads(x) for x in (args.out/'validation.jsonl').read_text().splitlines()]
    comparisons={ref:summarize(records,methods,baseline=ref) for ref in ('independent','bias','depth100','fullwidth')}
    dump(args.out/'matched_comparisons.json',comparisons)
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,
        note='All predeclared interventions retained. Interpret using named comparisons and Pareto controls, not best metric cherry-picking.'))


if __name__=='__main__':main()
