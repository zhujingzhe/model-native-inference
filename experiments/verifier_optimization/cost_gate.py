"""Revisit the original all-acceptance gate with the corrected fast verifier."""
import argparse
import json
import statistics as S
import torch
from common import ROOT, SOURCE, save
from selective_runtime import setup_selective
from neuron_mask_explore import install_channels
from phase_b_cost import stage_cost
from analyze_cost import paired_speedup


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    rows=[r for r in json.loads((SOURCE/'data/development.json').read_text())['validation'] if r['category'] in ('math','code')]
    rows.sort(key=lambda r:(r['category']!='math',r['id']))
    timings=json.loads((ROOT/'results/perf64/summary.json').read_text())['per_prompt']
    h,runner,plans=setup_selective(lt_path=ROOT/'results/lt_screen/chosen.json');runner.capture_style('selective_lt')
    for c in ('math','code'):
        name=f'75:category:{c}';install_channels(h,plans[name]);runner.capture(name,1)
    profiles=[]
    for i,row in enumerate(rows):
        ids=torch.tensor([row['input_ids']],device='cuda');runner.select_style('native')
        ref=runner.generate(ids,n=128,action='full')['tokens'];runner.select_style('selective_lt')
        for k in (4,8):
            for anchor in (0,32,64):
                value=stage_cost(runner,ids,ref,f'75:category:{row["category"]}',k,anchor)
                profiles.append(dict(id=row['id'],category=row['category'],**value))
        save(out/'profiles.json',profiles);print('COST_GATE',i+1,len(rows),flush=True)
    summary={}
    for k in (4,8):
        per_prompt=[S.mean(v['optimistic_ms_per_token'] for v in profiles if v['id']==r['id'] and v['k']==k) for r in rows]
        comps={}
        for name in ('ar','native_fullw8_k8','lt_fullw8_k8'):
            byid={r['id']:r['ms_token'] for r in timings[name]}
            comps[name]=paired_speedup([byid[r['id']] for r in rows],per_prompt)
        xs=[v for v in profiles if v['k']==k]
        summary[str(k)]=dict(draft_ms=S.mean(v['draft_gpu_ms'] for v in xs),verify_ms=S.mean(v['verify_gpu_ms'] for v in xs),
             optimistic_ms_token=S.mean(per_prompt),comparisons=comps,
             original_gate_feasible=comps['native_fullw8_k8']['speedup']>1.)
    result=dict(by_k=summary,records=len(profiles),prompts=len(rows),width=75,training_started=False,
          scope='empirical optimistic all-acceptance component-cost model; no CPU/tail/sync penalty; not measured deployment speedup')
    save(out/'summary.json',result);print('SUMMARY',json.dumps(result),flush=True)


if __name__=='__main__':main()
