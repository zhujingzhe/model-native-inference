"""R13 real-draft-hidden shortlist ranking and optimistic preparation costs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from draft_head_probe import linear_w8,graph_time
from probe import DATASETS,dump
from quant_draft import quantize
from roadmap_long_common import CAMPAIGN


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();torch.set_num_threads(4);(args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    dump(args.out/'design.json',dict(scope='Same observed mixed draft hidden, not a re-generated trajectory. Surviving-prefix positions only. Target label from native complete verifier.',
        shortlist='frequency4096/16384 from training only; top128 union from previous committed verifier outputs; union of history andfrequency4096',
        gate='If one-step accuracy loses >0.5 percentage points vs full W8, do not build this selector online: whole-head free cost ceiling is only2.824% of short K2 round.',
        cost='Isolated warm graph. Dynamic history gather and projection included, but CPU candidate construction and model cache eviction absent: optimistic component estimate only. Current-verifier top128 extraction charged separately.'))
    root=Path('/data1/hf_models/Qwen3-8B');index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(root/index['lm_head.weight'],framework='pt',device='cuda') as reader:weight=reader.get_tensor('lm_head.weight')
    packed=quantize(weight,8);del weight
    freq=json.loads((CAMPAIGN/'mixed_analysis/frequency.json').read_text());static={}
    for n in (4096,16384):
        ids=torch.tensor(sorted(freq[f'shortlist{n}']),device='cuda',dtype=torch.long)
        static[f'frequency{n}']=(ids,packed[0][ids].contiguous(),packed[1][ids].contiguous())
    manifest=json.loads((CAMPAIGN/'mixed_trace/manifest.json').read_text());records=[];timings=[]
    for row in manifest:
        if row['split']!='validation':continue
        trace=torch.load(CAMPAIGN/'mixed_trace'/row['path'],map_location='cpu',weights_only=True)
        for ri,r in enumerate(trace['rounds']):
            if not r['valid_pre_eos']:continue
            history=r['historical_candidates'];union=sorted(set(history)|set(freq['shortlist4096']))
            for j in range(2):
                if j>r['accepted']:continue
                x=r['draft_hidden'][j:j+1].cuda().contiguous();full=linear_w8(x,*packed);token=int(full.argmax())
                assert token==r['proposed'][j],(row['id'],ri,j,token,r['proposed'][j])
                targets=int(r['target'][j]);preds={};sizes={}
                for name in (*static,'history','union4096'):
                    if name in static:ids,w,s=static[name]
                    else:
                        values=history if name=='history' else union
                        ids=torch.tensor(values,device='cuda',dtype=torch.long)
                        w,s=packed[0][ids].contiguous(),packed[1][ids].contiguous()
                    prediction=int(ids[linear_w8(x,w,s).argmax()]) if len(ids) else -1
                    preds[name]=prediction;sizes[name]=len(ids)
                records.append(dict(id=row['id'],dataset=row['dataset'],round=ri,position=j,target=targets,full=token,predictions=preds,sizes=sizes))
                if ri==3 and j==0:
                    times={'full_w8':graph_time(lambda:linear_w8(x,*packed),50)}
                    for name,(ids,w,s) in static.items():times[name]=graph_time(lambda:linear_w8(x,w,s),50)
                    for name,values in [('history',history),('union4096',union)]:
                        if not values:continue
                        ids=torch.tensor(values,device='cuda',dtype=torch.long)
                        times[name+'_gather_project']=graph_time(lambda:linear_w8(x,packed[0][ids].contiguous(),packed[1][ids].contiguous()),50)
                    target_logits=full.repeat(3,1).contiguous()
                    times['verify_q3_top128']=graph_time(lambda:target_logits.topk(128,-1),50)
                    timings.append(dict(id=row['id'],dataset=row['dataset'],sizes=sizes,cost_ms=times))
        print('HEAD',row['id'],len(records),flush=True)
    summary={}
    for domain in ['all',*DATASETS]:
        rs=[r for r in records if domain=='all' or r['dataset']==domain];base=np.mean([r['full']==r['target'] for r in rs])
        summary[domain]=dict(n=len(rs),full_accuracy=base,methods={name:dict(accuracy=float(np.mean([r['predictions'][name]==r['target'] for r in rs])),
            repairs=sum(r['full']!=r['target'] and r['predictions'][name]==r['target'] for r in rs),
            new_errors=sum(r['full']==r['target'] and r['predictions'][name]!=r['target'] for r in rs)) for name in (*static,'history','union4096')})
    dump(args.out/'results.json',dict(summary=summary,records=records,timings=timings))
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,
        eligible=[name for name,v in summary['all']['methods'].items() if v['accuracy']>=summary['all']['full_accuracy']-.005]))


if __name__=='__main__':main()
