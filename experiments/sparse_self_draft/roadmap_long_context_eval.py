"""R14 2x2 FFN/attention and R17 INT8 draft read-view, complete long prompts."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from decode_attention import attention
from draft_head_probe import graph_time
from neuron_mask_explore import install_channels
from probe import dump
from roadmap_long_attention import ViewRunner,install_views,quant_update,view_attention
from roadmap_long_common import CAMPAIGN,evaluate,metadata,setup_dense,summarize
from roadmap_r02 import plan


@torch.inference_mode()
def check_kernels():
    rows=[]
    for capacity in (256,3200,8320):
        k=torch.randn(1,8,capacity,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
        view=(torch.empty_like(k,dtype=torch.int8),torch.empty_like(v,dtype=torch.int8),
              torch.empty(k.shape[:-1],device='cuda'),torch.empty(k.shape[:-1],device='cuda'))
        zero=torch.tensor(0,device='cuda');cache=SimpleNamespace(keys=k,values=v)
        quant_update(cache,view,zero,capacity);qk,qv,sk,sv=view
        assert torch.allclose(qk.float()*sk[...,None],k.float(),atol=.04,rtol=.02)
        for n in (1,3):
            q=torch.randn(1,n,32,128,device='cuda',dtype=torch.bfloat16);start=torch.tensor(capacity-n-7,device='cuda')
            original=attention(q,k,v,start,128**-.5)
            full=view_attention(q,k,v,start,128**-.5);equal=torch.equal(original,full)
            assert (original.float()-full.float()).abs().max()<=.001
            for window in (min(512,capacity),capacity):
                got=view_attention(q,k,v,start,128**-.5,window=window)
                pos=torch.arange(capacity,device='cuda')[None,:];last=start+torch.arange(n,device='cuda')[:,None]
                mask=(pos<=last)&(pos>=last-window+1)
                ref=F.scaled_dot_product_attention(q.transpose(1,2),k,v,attn_mask=mask[None,None],enable_gqa=True).transpose(1,2)
                error=float((got.float()-ref.float()).abs().max());assert error<.02
                rows.append(dict(capacity=capacity,n=n,window=window,max_abs=error,full_kernel_bitwise_equal=equal))
            quant=view_attention(q,qk,qv,start,128**-.5,scales=(sk,sv))
            relative=float((quant.float()-original.float()).norm()/original.float().norm());assert relative<.03
            rows.append(dict(capacity=capacity,n=n,quant_relative_l2=relative))
        # Actual conversion/read component costs; all-layer combined costs come from closed loop.
        rows.append(dict(capacity=capacity,full_conversion_ms=graph_time(lambda:quant_update(cache,view,zero,capacity),20),
            update3_ms=graph_time(lambda:quant_update(cache,view,start,3),60),
            bf16_core_q3_ms=graph_time(lambda:attention(q,k,v,start,128**-.5),30),
            int8_core_q3_ms=graph_time(lambda:view_attention(q,qk,qv,start,128**-.5,scales=(sk,sv)),30)))
    return rows


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);began=time.monotonic();torch.set_num_threads(4);torch.manual_seed(9303214)
    for f in (__file__,'roadmap_long_attention.py','roadmap_long_common.py'):shutil.copy2(f,args.out/Path(f).name)
    dump(args.out/'design.json',dict(r14='2x2 full W8 FFN vs75% FFN; full attention vs most recent512 positions; all last6 FFNs full width',
        r17='INT8 per-token/per-head K and V read-view plus FP32 scales, full BF16 authoritative target/shared cache retained; no target quantization',
        r17_cost='initial view construction charged to P; draft current-position update plus target verified-slot updates charged to D; extra view bytes included',
        lengths='16 complete LongBench contexts, four domains ×2 lengths ×2 prompts; no truncation',
        main_comparison='window75 and kv8 vs uniform75; full-width factor controls reported; >=2% D reduction with CI>1 for repeat qualification',
        scope='greedy64 ignoreEOS performance/acceptance; not completed-answer quality or strict lossless guarantee'))
    dump(args.out/'kernel_checks.json',check_kernels())
    h,sizes=setup_dense();ones=torch.ones(36,12288);cfg=plan('w100',[12288]*5,ones)
    sizes['packed_ffn_bytes']['w100']=install_channels(h,cfg)
    for action,base in [('w75_window','w75'),('w100_window','w100'),('w75_kv8','w75')]:h.neuron_bank[action]=h.neuron_bank[base]
    install_views(h);data=json.loads((CAMPAIGN/'long_context_dataset.json').read_text());dump(args.out/'dataset.json',data)
    methods=dict(ar={},uniform75=dict(action='w75',k=2),fullwidth=dict(action='w100',k=2),
        window75=dict(action='w75_window',k=2),window100=dict(action='w100_window',k=2),kv8=dict(action='w75_kv8',k=2))
    dump(args.out/'methods.json',methods);records=[];mem=[]
    for bucket,capacity in [('2k',3200),('8k',8320)]:
        rows=[r for r in data['validation'] if r['bucket']==bucket]
        runner=ViewRunner(h,.75,5,[2],max_cache=capacity);runner.init_views()
        for action in ('w75','w100','w75_window','w100_window','w75_kv8'):runner.capture(action,1)
        # Read-view updates may change only the additional view, never the full target output.
        ids=h.ids(rows[0]['prompt']);runner.prefill(ids);first=runner.token.clone();prefix=ids.shape[1]
        runner.inputs[3].copy_(first.expand(1,3));runner.start.fill_(prefix)
        before=runner.replay('full',3).clone();cache_before=[(c.keys[:,:,:prefix+3].clone(),c.values[:,:,:prefix+3].clone()) for c in runner.cache.layers]
        h.use_quant_view=True;runner.start.fill_(prefix);after=runner.replay('full',3).clone();h.use_quant_view=False
        assert torch.equal(before,after)
        assert all(torch.equal(k,c.keys[:,:,:prefix+3]) and torch.equal(v,c.values[:,:,:prefix+3]) for (k,v),c in zip(cache_before,runner.cache.layers))
        del cache_before
        kv_bytes=sum(c.keys.numel()*c.keys.element_size()*2 for c in runner.cache.layers)
        extra=sum(t.numel()*t.element_size() for view in h.quant_views.values() for t in view)
        mem.append(dict(bucket=bucket,capacity=capacity,authoritative_kv_bytes=kv_bytes,additional_quant_view_bytes=extra,
                        quant_target_logits_and_cache_equal=True))
        evaluate(h,runner,rows,methods,args.out,phase=bucket,repeats=3)
        records.extend(json.loads(x) for x in (args.out/f'{bucket}.jsonl').read_text().splitlines())
        del runner;h.quant_views.clear();gc.collect();torch.cuda.empty_cache()
    summary=summarize(records,methods);dump(args.out/'summary.json',summary);dump(args.out/'memory.json',mem)
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,metadata=metadata(),**sizes,
        repeat_eligible=[n for n in ('window75','kv8') if summary[n]['vs_uniform75']['latency_reduction']>=.02 and summary[n]['vs_uniform75']['speedup_ci95'][0]>1]))


if __name__=='__main__':main()
