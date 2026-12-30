"""MoE coverage-matched full-model screen; no width/quantization confound."""
import argparse
import json
from pathlib import Path
import time
import types

import torch
import torch.nn.functional as F
import triton

from decode_attention import install_attention
from expert_kernels import execute_experts,register
from moe_width_explore import narrow_weights
from probe import DATASETS,Probe,dump
from quant_draft import pack
from roadmap_affine import _affine_writeback
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata
from roadmap_long_mixed_analysis import reduced_ridge,predict
from runtime_kernels import install_norms


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,choices=[512,768],required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--diagnostic',type=Path,default=CAMPAIGN/'moe_diagnostic_v2')
    p.add_argument('--score',choices=['norm','shrink'],default='norm')
    p.add_argument('--all-dev',action='store_true');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    torch.set_num_threads(4);torch.manual_seed(9303225);(args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(args.out/'design.json',dict(width=args.width,topk=4,quant_layers=list(range(32)),rescue_full_bf16_top8_layers=list(range(32,40)),
        remaining='layers40–47 BF16 full-width top4, exactly identical in both width runs',
        score=args.score,score_scope='Norm control; or fixed training-only per-expert activation with count/(count+16) layer-mean shrinkage. One score held fixed before full-model evaluation.',
        comparison='width512 vs width768, same W8 coverage32, target unchanged; each process includes full AR and3 interleaved repetitions',
        r27='width768 process applies training-fitted bias/scalar to layers8/24. Rank8/16 hidden residual fits first require >=5% residual-MSE reduction vs bias in a prompt-held-out split of calibration (16 fit/8 check), then refit24; no development tuning or target changes.',
        data='8 development prompts first; expand to32 only if useful candidate passes practical gate',
        r26='K1/2/4 on incumbent width768; all verification routers/top8 and BF16 weights unchanged'))
    h=Probe('/data1/hf_models/Qwen3-30B-A3B-Instruct-2507');register();h.config._experts_implementation='local_fused'
    install_norms(h);install_attention(h);h.comp_mode=None;size=0;comp={}
    h.action='full';probe_x=torch.randn(1,3,2048,device='cuda',dtype=torch.bfloat16)
    reference={q:h.body.layers[24].mlp(probe_x[:,:q]).clone() for q in (1,3)}
    parameters=[(p,p.data_ptr()) for p in h.model.parameters()]
    calibration=None
    if (args.width==512 and args.score=='shrink') or args.width==768:
        source=Path(json.loads((args.diagnostic/'completion.json').read_text())['calibration_source'])
        traces=[torch.load(source/f'train_{i:02d}.pt',map_location='cpu',weights_only=True) for i in range(24)]
        calibration=dict(x=torch.cat([r['x'] for r in traces]),ids=torch.cat([r['ids'] for r in traces]))
        if args.width==768:
            held=set()
            for domain in DATASETS:held.update(i for i in [i for i,r in enumerate(traces) if r['dataset']==domain][-2:])
            calibration.update(weights=torch.cat([r['weights'] for r in traces]),y=torch.cat([r['y'] for r in traces]),
                held=torch.cat([torch.full((len(r['x']),),i in held,dtype=torch.bool) for i,r in enumerate(traces)]))
        del traces
    rank_diagnostics={};rank_fits={};rank_training={}
    if args.width==768:
        source=torch.load(args.diagnostic/'compensation.pt',map_location='cpu',weights_only=True)
        for li in (8,24):comp[li]=dict(bias=source[li]['bias'].cuda().bfloat16(),scale=torch.tensor(source[li]['scale'],device='cuda'))
    for li,layer in enumerate(h.body.layers[:32]):
        m=layer.mlp;experts=m.experts
        if args.width==512 and calibration is not None:
            x=calibration['x'][:,li].cuda();route=calibration['ids'][:,li]
            counts=torch.bincount(route.flatten(),minlength=128).cuda().float();means=torch.zeros(128,768,device='cuda')
            for e in range(128):
                rows=(route==e).any(-1).nonzero().flatten()
                if len(rows):
                    g,u=F.linear(x[rows.cuda()],experts.gate_up_proj[e]).chunk(2,-1);means[e]=(F.silu(g)*u).float().abs().mean(0)
            prior=(means*counts[:,None]).sum(0)/counts.sum();alpha=counts/(counts+16)
            score=alpha[:,None]*means+(1-alpha[:,None])*prior
            selected=score.argsort(dim=-1,stable=True)[:,-512:].sort(-1).values
            source_gu=experts.gate_up_proj
            gu=torch.cat([source_gu[:,:768].gather(1,selected[:,:,None].expand(-1,-1,2048)),source_gu[:,768:].gather(1,selected[:,:,None].expand(-1,-1,2048))],1).contiguous()
            down=experts.down_proj.gather(2,selected[:,None,:].expand(-1,2048,-1)).contiguous()
        else:gu,down,selected=narrow_weights(experts.gate_up_proj,experts.down_proj,args.width)
        packed=pack(gu,down,8)
        size+=sum(t.numel()*t.element_size() for t in packed.values() if isinstance(t,torch.Tensor))
        if args.width==768 and li in (8,24):
            values=calibration['x'][:,li];outputs=[]
            for lo in range(0,len(values),16):
                outputs.append(execute_experts(values[lo:lo+16].cuda().contiguous(),calibration['ids'][lo:lo+16,li,:4].cuda(),
                    calibration['weights'][lo:lo+16,li,:4].cuda(),**packed).cpu())
            residual=calibration['y'][:,(8,24,40).index(li)].float()-torch.cat(outputs).float()
            xt=values.float();held=calibration['held'];bias=residual[~held].mean(0)
            errors={'bias':float((residual[held]-bias).square().sum())}
            rank_training[li]=(xt,residual)
            for rank in (8,16):
                fitted=reduced_ridge(xt[~held],residual[~held],rank=rank)
                errors[f'rank{rank}']=float((residual[held]-predict(xt[held],fitted)).square().sum())
            rank_diagnostics[li]=errors
            print('MOE_RANK_FIT',li,errors,flush=True)
        original=m.forward
        def forward(module,x,_original=original,_packed=packed,_li=li):
            if h.action=='full':return _original(x)
            flat=x.reshape(1,-1);_,routing,ids=module.gate(flat)
            y=execute_experts(flat,ids[:,:4],routing[:,:4],**_packed)
            if _li in comp and h.comp_mode:
                if h.comp_mode.startswith('rank'):
                    fitted=comp[_li][h.comp_mode]
                    y=y+(flat@fitted['u'])@fitted['v']+fitted['bias']
                else:
                    out=torch.empty_like(y);bias=comp[_li]['bias'] if h.comp_mode=='bias' else y
                    scale=comp[_li]['scale'] if h.comp_mode=='scale' else y
                    _affine_writeback[(triton.cdiv(2048,256),)](y,bias,scale,out,2048,h.comp_mode=='bias',h.comp_mode=='scale',256,num_warps=4,enable_fp_fusion=False)
                    y=out
            return y.reshape_as(x)
        m.forward=types.MethodType(forward,m);del gu,down,selected,packed
        if (li+1)%8==0:print('MOE_FULL_PACK',li+1,size,flush=True)
    rank_passed=[]
    if args.width==768:
        base=sum(r['bias'] for r in rank_diagnostics.values())
        for rank in (8,16):
            name=f'rank{rank}'
            if sum(r[name] for r in rank_diagnostics.values())<.95*base:
                rank_passed.append(name);rank_fits[name]={}
                for li,(xt,yt) in rank_training.items():
                    fit=reduced_ridge(xt,yt,rank=rank);rank_fits[name][li]=fit
                    comp[li][name]=dict(u=fit['u'].cuda().bfloat16(),v=fit['v'].cuda().bfloat16(),
                        bias=(fit['ymean']-fit['xmean']@fit['u']@fit['v']).cuda().bfloat16())
        torch.save(rank_fits,args.out/'rank_fits.pt')
        dump(args.out/'rank_screen.json',dict(errors=rank_diagnostics,passed=rank_passed,
            held_positions=int(calibration['held'].sum()),total_positions=len(calibration['x']),
            gate='At least5% pooled residual SSE reduction vs bias on8 training-held prompts; no development fitting'))
        del calibration,rank_training
    h.action='full'
    checks={f'layer24_q{q}_exact':torch.equal(reference[q],h.body.layers[24].mlp(probe_x[:,:q])) for q in (1,3)}
    checks['parameter_storage_unchanged']=all(p.data_ptr()==ptr for p,ptr in parameters)
    assert all(checks.values());dump(args.out/'target_checks.json',checks);del parameters,reference,probe_x
    runner=CampaignRunner(h,.5,4,[1,2,4]);runner.graphs['top4',1]=runner.graphs[4,1];runner.outputs['top4',1]=runner.outputs[4,1]
    methods=dict(ar={},top4=dict(action='top4',k=2))
    if args.width==768:
        methods.update(k1=dict(action='top4',k=1),k4=dict(action='top4',k=4))
        for name in ('bias','scale',*rank_passed):
            h.comp_mode=name;old=runner.graphs[4,1],runner.outputs[4,1];runner.capture(4,1)
            runner.graphs[name,1]=runner.graphs[4,1];runner.outputs[name,1]=runner.outputs[4,1]
            runner.graphs[4,1],runner.outputs[4,1]=old;methods[name]=dict(action=name,k=2)
        h.comp_mode=None
    data=json.loads((CAMPAIGN/'dataset.json').read_text());rows=data['validation'] if args.all_dev else [r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
    dump(args.out/'dataset.json',dict(validation=rows));dump(args.out/'methods.json',methods)
    dump(args.out/'metadata.json',dict(metadata(),packed_bytes=size,original_parameter_devices=sorted({str(p.device) for p in h.model.parameters()})))
    evaluate(h,runner,rows,methods,args.out,baseline='top4')
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=='__main__':main()
