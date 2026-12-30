"""R24–R28 bounded MoE diagnostics; fixed precision/coverage controls."""
import argparse
import json
from pathlib import Path
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from decode_attention import install_attention
from draft_head_probe import graph_time
from expert_kernels import execute_experts,register
from probe import DATASETS,Probe,dump
from quant_draft import pack
from roadmap_long_common import CAMPAIGN,CampaignRunner,metadata
from roadmap_long_cost import micro
from runtime_followup import accept_with_bonus
from runtime_kernels import install_norms


MODEL='/data1/hf_models/Qwen3-30B-A3B-Instruct-2507'
LAYERS=(8,24,40)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--calibration-from',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();torch.set_num_threads(4);torch.manual_seed(9303224)
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(args.out/'design.json',dict(model=MODEL,layers=list(LAYERS),native_calibration='24 training prompts, at most32 post-prefill q1 positions, natural EOS',
        r24='same input local controls; free/fixed-token K2 interventions on8 disjoint development prompts atanchors0/16; only layers8/24/40 changed; same W8 coverage in all arms',
        masks='expert-specific training activation, count/(count+16) shrinkage to layer mean, weight-norm product, random; all fixed before development',
        r25='local actual native/draft input costs top4x768/top4x512/top6(3x768+3x256)/top8x384; same precision; not full-model speedup',
        r26='native target q1/2/3/5 cost; K1/2/4 actual proposal expert unions and measured native verification costs; target routing unchanged',
        r27='global layer bias/scale fitted from frozen native training outputs, evaluated at held native/mixed inputs; larger training only after signal',
        r28='all original parameters resident onCUDA; inspect actual bytes and trace scope, do not manufacture offload',
        scope='Three-layer causal/local minimum, followed separately by full32-layer quantization-coverage-matched closed-loop controls. Not a claim about all MoE models.'))
    h=Probe(MODEL);register();h.config._experts_implementation='local_fused';install_norms(h);install_attention(h)
    runner=CampaignRunner(h,.5,4,[1,2,4]);data=json.loads((CAMPAIGN/'dataset.json').read_text())
    active=[False];cache={};handles=[]
    for li,layer in enumerate(h.body.layers):
        def pre(module,a,_li=li):
            if active[0]:cache['x'][_li]=a[0][0].clone()
        def gate(module,a,y,_li=li):
            if active[0]:cache['gate'][_li]=(y[0].float().softmax(-1),y[1].clone(),y[2].clone())
        handles.extend([layer.mlp.register_forward_pre_hook(pre),layer.mlp.gate.register_forward_hook(gate)])
        if li in LAYERS:
            def post(module,a,y,_li=li):
                if active[0]:cache['y'][_li]=y[0].clone()
            handles.append(layer.mlp.register_forward_hook(post))
    def observe(action,q):
        cache.clear();cache.update(x={},gate={},y={});active[0]=True;tokens=runner.forward(action,q).clone();active[0]=False
        prob=torch.stack([cache['gate'][li][0] for li in range(48)],1)
        top9=prob.topk(9,-1).values
        return dict(tokens=tokens[0].cpu(),x=torch.stack([cache['x'][li] for li in range(48)],1).cpu(),
            y=torch.stack([cache['y'][li] for li in LAYERS],1).cpu(),
            ids=torch.stack([cache['gate'][li][2] for li in range(48)],1).cpu(),
            weights=torch.stack([cache['gate'][li][1] for li in range(48)],1).cpu(),gap=(top9[:,:,7]-top9[:,:,8]).cpu())
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);native=[]
    for ri,row in enumerate(data['train']):
        if args.calibration_from:
            trace=torch.load(args.calibration_from/f'train_{ri:02d}.pt',map_location='cpu',weights_only=True)
            assert trace['id']==row['id'];native.append(trace);continue
        runner.prefill(h.ids(row['prompt']));steps=[]
        if int(runner.token.item()) not in eos:
            for pos in range(32):
                step=observe('full',1);steps.append(step)
                if int(step['tokens'][0]) in eos:break
        assert steps
        trace={k:torch.cat([s[k] for s in steps]) for k in steps[0]};trace.update(id=row['id'],dataset=row['dataset'])
        torch.save(trace,args.out/f'train_{ri:02d}.pt');native.append(trace);print('MOE_NATIVE',ri+1,24,len(steps),flush=True)
    x=torch.cat([r['x'] for r in native]);ids=torch.cat([r['ids'] for r in native]);weights=torch.cat([r['weights'] for r in native]);ys=torch.cat([r['y'] for r in native])
    counts=torch.stack([torch.bincount(ids[:,li].flatten(),minlength=128) for li in range(48)])
    dump(args.out/'coverage.json',dict(positions=len(x),counts=counts.tolist(),unseen_per_layer=(counts==0).sum(1).tolist(),
        below8_per_layer=(counts<8).sum(1).tolist(),below32_per_layer=(counts<32).sum(1).tolist(),parameter_bytes=sum(p.numel()*p.element_size() for p in h.model.parameters()),
        parameter_devices=sorted({str(p.device) for p in h.model.parameters()}),offloaded_parameters=sum(p.numel() for p in h.model.parameters() if p.device.type!='cuda'),
        r28='No CPU/Flash expert offload or cross-GPU expert communication exists in this run. No prefetch experiment is justified by this resident setup.'))
    banks={};selections={};packed_bytes=0
    for li in LAYERS:
        m=h.body.layers[li].mlp;expert=m.experts;means=torch.zeros(128,768,device='cuda');xl=x[:,li].cuda()
        for e in range(128):
            rows=(ids[:,li]==e).any(-1).nonzero().flatten()
            if len(rows):
                g,u=F.linear(xl[rows.cuda()],expert.gate_up_proj[e]).chunk(2,-1);means[e]=(F.silu(g)*u).float().abs().mean(0)
        count=counts[li].cuda().float();prior=(means*count[:,None]).sum(0)/count.sum();alpha=count/(count+16)
        shrink=alpha[:,None]*means+(1-alpha[:,None])*prior
        gu=expert.gate_up_proj;wd=expert.down_proj
        norm=gu[:,:768].float().square().mean(-1)*gu[:,768:].float().square().mean(-1)*wd.float().square().mean(-2)
        scores=dict(activation=means,shrink=shrink,norm=norm,random=torch.rand_like(means))
        banks[li]={};selections[li]={}
        for name,width,score in [('full',768,norm),('norm512',512,norm),('activation512',512,means),('shrink512',512,shrink),('random512',512,scores['random']),('norm384',384,norm),('norm256',256,norm)]:
            selected=score.argsort(dim=-1,stable=True)[:,-width:].sort(-1).values
            new_gu=torch.cat([gu[:,:768].gather(1,selected[:,:,None].expand(-1,-1,2048)),gu[:,768:].gather(1,selected[:,:,None].expand(-1,-1,2048))],1).contiguous()
            new_down=wd.gather(2,selected[:,None,:].expand(-1,2048,-1)).contiguous();banks[li][name]=pack(new_gu,new_down,8)
            selections[li][name]=selected.cpu();packed_bytes+=sum(t.numel()*t.element_size() for t in banks[li][name].values() if isinstance(t,torch.Tensor))
            del new_gu,new_down
        print('MOE_PACK',li,packed_bytes,flush=True)
    torch.save(selections,args.out/'selected_channels.pt')
    policies=dict(quant8=('full',8),top4=('full',4),narrow8=('norm512',8),narrow4=('norm512',4),
                  activation8=('activation512',8),shrink8=('shrink512',8),random8=('random512',8),half8=('norm384',8),mixed6=('mixed',6))
    def local(li,flat,selected,routing,action):
        bank,topk=policies[action]
        if bank=='mixed':
            return execute_experts(flat,selected[:,:3],routing[:,:3],**banks[li]['full'])+execute_experts(flat,selected[:,3:6],routing[:,3:6],**banks[li]['norm256'])
        return execute_experts(flat,selected[:,:topk],routing[:,:topk],**banks[li][bank])
    for li,layer in enumerate(h.body.layers):
        module=layer.mlp;original=types.MethodType(type(module).forward,module)
        def forward(module,value,_li=li,_original=original):
            if _li not in LAYERS or h.action not in policies:return _original(value)
            flat=value.reshape(-1,value.shape[-1]);_,routing,selected=module.gate(flat)
            return local(_li,flat,selected,routing,h.action).reshape_as(value)
        module.forward=types.MethodType(forward,module)
    for action in policies:runner.capture(action,1)
    costs={str(q):micro(runner,h.ids(data['validation'][0]['prompt']),'full',q) for q in (1,2,3,5)};dump(args.out/'target_costs.json',costs)
    # Small constant compensation; fixed local training targets and no development fitting.
    compensation={}
    for ci,li in enumerate(LAYERS):
        outputs=[]
        for lo in range(0,len(x),16):outputs.append(local(li,x[lo:lo+16,li].cuda().contiguous(),ids[lo:lo+16,li].cuda(),weights[lo:lo+16,li].cuda(),'top4').cpu())
        predicted=torch.cat(outputs).float();target=ys[:,ci].float();residual=target-predicted
        compensation[li]=dict(bias=residual.mean(0),scale=float((target*predicted).sum()/predicted.square().sum()))
    torch.save(compensation,args.out/'compensation.pt')
    scouts=[r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
    diagnostics=[];local_rows=[];union_rows=[]
    for ri,row in enumerate(scouts):
        input_ids=h.ids(row['prompt']);native_tokens=runner.generate(input_ids,24)['tokens']
        for anchor in (0,16):
            runner.prefill(input_ids)
            for _ in range(anchor):runner.replay('full',1)
            prefix=input_ids.shape[1]+anchor;seed=runner.token.clone();reference=[]
            for j in range(2):
                runner.start.fill_(prefix+j);runner.token.fill_(native_tokens[anchor+j]);reference.append(observe('full',1))
            for action in ('quant8','top4','narrow8','narrow4'):
                for regime in ('fixed','free'):
                    runner.start.fill_(prefix);runner.token.copy_(seed);observed=[]
                    for j in range(2):
                        if regime=='fixed':runner.token.fill_(native_tokens[anchor+j])
                        observed.append(observe(action,1))
                    proposed=[int(o['tokens'][0]) for o in observed]
                    runner.inputs[3].copy_(torch.tensor([[int(seed.item()),*proposed]],device='cuda'));runner.start.fill_(prefix)
                    target=observe('full',3);new,accepted=accept_with_bonus(proposed,target['tokens'].tolist())
                    if regime=='fixed':accepted=None  # Fixed-input predictions are not an autoregressive candidate chain.
                    if regime=='fixed':
                        assert torch.equal(observed[0]['ids'][0,:9],reference[0]['ids'][0,:9])
                    overlaps=[];errors=[];first=[]
                    for actual,ref in zip(observed,reference):
                        ov=[len(set(a.tolist())&set(b.tolist()))/8 for a,b in zip(actual['ids'][0],ref['ids'][0])]
                        overlaps.append(ov);first.append(next((i for i,v in enumerate(ov) if v<1),None))
                        errors.append(((actual['x'].float()-ref['x'].float()).norm(dim=-1)/ref['x'].float().norm(dim=-1).clamp_min(1.e-9))[0].tolist())
                    diagnostics.append(dict(id=row['id'],dataset=row['dataset'],anchor=anchor,action=action,regime=regime,accepted=accepted,
                        proposed=proposed,target=target['tokens'].tolist(),route_overlap=overlaps,hidden_relative_l2=errors,first_route_difference=first,
                        gap_reference=[r['gap'][0].tolist() for r in reference],gap_actual=[r['gap'][0].tolist() for r in observed]))
                    if anchor==0 and regime=='free' and action=='top4':
                        for origin,trace in [('native',reference[0]),('draft',observed[0])]:
                            for ci,li in enumerate(LAYERS):
                                value=trace['x'][:,li].cuda().contiguous();selected=trace['ids'][:,li].cuda();routing=trace['weights'][:,li].cuda()
                                ref=h.body.layers[li].mlp.experts(value,selected,routing).float();predictions={};times={}
                                for name in policies:
                                    output=local(li,value,selected,routing,name);predictions[name]=float((output.float()-ref).square().sum()/ref.square().sum())
                                    times[name]=graph_time(lambda:local(li,value,selected,routing,name),20)
                                base=local(li,value,selected,routing,'top4').float();c=compensation[li]
                                predictions['bias4']=float((base+c['bias'].cuda()-ref).square().sum()/ref.square().sum())
                                predictions['scale4']=float((base*c['scale']-ref).square().sum()/ref.square().sum())
                                local_rows.append(dict(id=row['id'],dataset=row['dataset'],origin=origin,layer=li,relative_mse=predictions,gpu_ms=times))
            if anchor==0:
                for k in (1,2,4):
                    runner.start.fill_(prefix);runner.token.copy_(seed);draft=[]
                    for _ in range(k):draft.append(observe('top4',1))
                    proposed=[int(d['tokens'][0]) for d in draft];runner.inputs[k+1].copy_(torch.tensor([[int(seed.item()),*proposed]],device='cuda'));runner.start.fill_(prefix)
                    target=observe('full',k+1)
                    unions=[len(torch.unique(target['ids'][:,li])) for li in range(48)]
                    draft_union=[len(torch.unique(torch.cat([d['ids'][:,li] for d in draft]))) for li in range(48)]
                    trials=[]
                    for _ in range(3):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
                        for _ in range(8):runner.start.fill_(prefix);runner.replay('full',k+1)
                        b.record();b.synchronize();trials.append(a.elapsed_time(b)/8)
                    gpu_ms=float(np.median(trials))
                    union_rows.append(dict(id=row['id'],dataset=row['dataset'],k=k,verify_union=unions,draft_router_top8_union=draft_union,
                        verify_gpu_ms=gpu_ms,accepted=accept_with_bonus(proposed,target['tokens'].tolist())[1]))
        dump(args.out/'routing.json',diagnostics);dump(args.out/'local_costs.json',local_rows);dump(args.out/'unions.json',union_rows)
        print('MOE_DIAG',ri+1,len(scouts),flush=True)
    for handle in handles:handle.remove()
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,metadata=metadata(),packed_bytes=packed_bytes,
        calibration_source=str(args.calibration_from or args.out),
        diagnostics=len(diagnostics),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        note='Local/counterfactual diagnostics only; no end-to-end speed or task-quality claim from these component probes.'))


if __name__=='__main__':main()
