"""Freshly reload trained W8 banks; frozen target and verifier; untimed diagnostics separate."""
import argparse
import json
import random
import time
import torch
from pilot_common import ROOT,VERIFY,SOURCE,SEED,save
from common import regression_rows,first_difference
from selective_runtime import setup_selective
from neuron_mask_explore import install_channels
from recovery_runtime import natural_generate
from student import load_packed


@torch.inference_mode()
def setup(out,capacity):
    h,runner,plans=setup_selective(max_cache=capacity,lt_path=VERIFY/'results/lt_screen/chosen.json')
    runner.capture_style('selective_lt')
    data=json.loads((ROOT/'data/dataset.json').read_text())
    ids=torch.tensor([data['validation'][0]['input_ids']],device='cuda')
    original=runner.generate(ids,n=64)['tokens']
    versions={n:(p.data_ptr(),p._version) for n,p in h.model.named_parameters()}
    for name in ('75:global','75:category:math','75:category:code'):
        install_channels(h,plans[name]);runner.capture(name,1)
    checks={}
    for domain in ('math','code'):
        for mask in ('global','category'):
            name=f'trained:{domain}:{mask}'
            path=ROOT/'training'/f'{domain}_{mask}'/'packed_w8.pt'
            metadata=load_packed(h,path,name,expected_domain=domain)
            control='75:global' if mask=='global' else f'75:category:{domain}'
            changes=[]
            for layer,(left,right) in enumerate(zip(h.neuron_bank[name],h.neuron_bank[control])):
                diff={k:int((left[k]!=right[k]).sum()) for k in ('wg','wd','sg','sd')}
                changes.append(dict(layer=layer,changed=diff))
                assert any(diff.values()) if layer<30 else not any(diff.values())
            runner.capture(name,1)
            checks[name]=dict(path=str(path),metadata=metadata,changes=changes)
    assert versions=={n:(p.data_ptr(),p._version) for n,p in h.model.named_parameters()}
    assert original==runner.generate(ids,n=64)['tokens']
    save(out/'load_checks.json',dict(banks=checks,target_parameter_versions_unchanged=True,
        target_sentinel_tokens_unchanged=True,all_banks_resident=True,
        allocated_bytes=torch.cuda.memory_allocated(),torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),cache_capacity=capacity))
    runner.select_style('selective_lt')
    return h,runner,data


def methods(domain):
    choices={'ar':('full',0),'fullw8_k8':('100:fullw8',8)}
    for mask in ('global','category'):
        control='75:global' if mask=='global' else f'75:category:{domain}'
        for k in (4,8):
            choices[f'untrained_{mask}_k{k}']=(control,k)
            choices[f'trained_{mask}_k{k}']=(f'trained:{domain}:{mask}',k)
    return choices


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['regression','performance','natural','profile'],required=True)
    p.add_argument('--tokens',type=int,choices=[64,256],default=256);a=p.parse_args()
    out=ROOT/'results'/(a.mode+(f'_{a.tokens}' if a.mode in ('performance','profile') else ''))
    out.mkdir(parents=True,exist_ok=False)
    h,runner,data=setup(out,4096 if a.mode=='natural' else 1024)
    rows=regression_rows() if a.mode=='regression' else list(data['validation'])
    if a.mode=='profile':
        # Diagnostic-only, fixed input order; no selection by measured outcome.
        selected=[]
        for category in ('math','code'):
            selected.extend([r for r in rows if r['category']==category][:4])
        rows=selected
    random.Random(SEED).shuffle(rows)
    save(out/'design.json',dict(mode=a.mode,ids=[r['id'] for r in rows],seed=SEED,
        tokens=2048 if a.mode=='natural' else (64 if a.mode=='regression' else a.tokens),
        repeats=3 if a.mode=='performance' else 1,independent_final_test=False,
        verifier='selective_lt',original_ar_unchanged=True,
        timing='P through first token; D remaining tokens; wallclock; batch1 single A800; no instrumentation in performance',
        fixed_length_ignores_eos=a.mode!='natural',known_category=True,
        profiling_subset='first four frozen development rows per domain' if a.mode=='profile' else None))
    count=0;errors=[];started=time.time()
    with (out/'records.jsonl').open('x') as f:
        for i,row in enumerate(rows):
            ids=torch.tensor([row['input_ids']],device='cuda')
            if a.mode=='regression':
                options={'ar':('full',0),'fullw8_k8':('100:fullw8',8)}
                for domain in ('math','code'):
                    for mask in ('global','category'):
                        for k in (4,8):options[f'{domain}_{mask}_k{k}']=(f'trained:{domain}:{mask}',k)
            else:options=methods(row['category'])
            if a.mode=='performance':
                for action,k in options.values():runner.generate(ids,n=16,action=action,k=k)
            for repeat in range(3 if a.mode=='performance' else 1):
                order=list(options);random.Random(SEED+i+repeat*1000+a.tokens).shuffle(order)
                outputs={}
                for name in order:
                    action,k=options[name]
                    if a.mode=='natural':v=natural_generate(runner,ids,action=action,k=k,n=2048)
                    else:v=runner.generate(ids,n=64 if a.mode=='regression' else a.tokens,
                        action=action,k=k,profile=a.mode=='profile')
                    outputs[name]=v
                for name,v in outputs.items():
                    v['first_difference']=first_difference(outputs['ar']['tokens'],v['tokens'])
                    v['equal_ar']=outputs['ar']['tokens']==v['tokens']
                    if not v['equal_ar']:errors.append(dict(id=row['id'],method=name,repeat=repeat,first_difference=v['first_difference']))
                record=dict(id=row['id'],category=row['category'],repeat=repeat,order=order,outputs=outputs)
                f.write(json.dumps(record)+'\n');f.flush();count+=1
                if errors:
                    save(out/'failure.json',dict(errors=errors,records=count,reason='output consistency gate; no speedup acceptance'))
                    raise RuntimeError(f'AR divergence: {errors}')
            actual_tokens=2048 if a.mode=='natural' else (64 if a.mode=='regression' else a.tokens)
            print('EVAL',a.mode,actual_tokens,i+1,len(rows),'elapsed',round(time.time()-started,1),flush=True)
    save(out/'completion.json',dict(prompts=len(rows),records=count,mismatches=errors,seconds=time.time()-started))


if __name__=='__main__':main()
