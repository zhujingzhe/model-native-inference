"""Single-card interleaved wall times, unchanged fast AR, matched verifier ablations."""
import argparse
import json
import random
import torch
from common import ROOT, SOURCE, save
from selective_runtime import setup_selective
from neuron_mask_explore import install_channels


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--tokens',type=int,choices=[64,256],required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    gate=json.loads((ROOT/'results/regression/summary.json').read_text())
    assert gate['prompts']==96 and gate['ar_old_matches']==96 and not any(gate['mismatches'].values())
    h,runner,plans=setup_selective(lt_path=ROOT/'results/lt_screen/chosen.json')
    for style in ('row_linears','selective_lt'):runner.capture_style(style)
    for tag in ('global','category:math','category:code'):
        name=f'75:{tag}';install_channels(h,plans[name]);runner.capture(name,1)
    source=json.loads((SOURCE/'data/development.json').read_text())['validation']
    rows=[r for r in source if r['category'] in ('math','code')]
    save(out/'design.json',dict(tokens=a.tokens,rows=[r['id'] for r in rows],repeats=3,
         original_ar_unchanged=True,old_fast_full_is_not_exact=True,independent_test=False,
         timing='P includes prefill and first token; D next n-1 tokens; fixed length ignoring EOS; wallclock, no profiling',
         scope='single A800, prototype, batch1, no vLLM claim',cache_capacity=runner.max_cache))
    save(out/'memory.json',dict(allocated_bytes=torch.cuda.memory_allocated(),all_banks_resident=True,
                               torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    records=[]
    with (out/'records.jsonl').open('x') as f:
        for i,row in enumerate(rows):
            ids=torch.tensor([row['input_ids']],device='cuda')
            methods={'ar':('native','full',0),'native_fullw8_k8':('native','100:fullw8',8),
                     'slow_fullw8_k8':('row_linears','100:fullw8',8),'lt_fullw8_k8':('selective_lt','100:fullw8',8),
                     'slow_category75_k4':('row_linears',f'75:category:{row["category"]}',4)}
            for tag in ('global','category'):
                for k in (4,8):
                    action=f'75:{tag}' if tag=='global' else f'75:category:{row["category"]}'
                    methods[f'lt_{tag}75_k{k}']=('selective_lt',action,k)
            for style,action,k in methods.values():
                runner.select_style(style);runner.generate(ids,n=16,action=action,k=k)
            for repeat in range(3):
                order=list(methods);random.Random(100250+i+100*repeat+a.tokens).shuffle(order)
                outputs={}
                for name in order:
                    style,action,k=methods[name];runner.select_style(style)
                    outputs[name]=runner.generate(ids,n=a.tokens,action=action,k=k)
                for name,value in outputs.items():value['equal_ar']=value['tokens']==outputs['ar']['tokens']
                r=dict(id=row['id'],category=row['category'],repeat=repeat,order=order,outputs=outputs)
                f.write(json.dumps(r)+'\n');f.flush();records.append(r)
            print('PERF',a.tokens,i+1,len(rows),'candidate_mismatches',sum(not r['outputs']['lt_category75_k4']['equal_ar'] for r in records),flush=True)
    save(out/'completion.json',dict(records=len(records),prompts=len(rows),tokens=a.tokens))


if __name__=='__main__':main()
