"""R01 equal-budget native position coverage, all planned controls retained."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch

from neuron_mask_explore import install_channels
from probe import DATASETS,dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata,setup_dense,summarize
from roadmap_r02 import plan


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--frozen',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    for f in ('roadmap_long_calibration_eval.py','roadmap_long_common.py','LONG_ROADMAP_PROTOCOL.md'):shutil.copy2(f,args.out/f)
    dump(args.out/'design.json',dict(candidates=['front192','uniform192','random192','front768','uniform768','random768'],
        frozen=['width 9216 in first30, full last6','W8 FFN/head','K2','same 24 training prompts','argmax advancement'],
        selection='8 development prompts select uniform192 or uniform768 by D vs legacy uniform75; freeze before 32 prompt validation',
        primary='chosen uniform vs same-budget front; require >=2% D reduction and CI>1; additionally CI>1 vs legacy uniform75 and R02',
        controls='same-budget random and front; six candidates all reported; no validation labels in activation scores',
        scope='native positions in observed first128 window; mixed-KV calibration not covered by this comparison'))
    h,sizes=setup_dense();data=json.loads((CAMPAIGN/'dataset.json').read_text());dump(args.out/'dataset.json',data)
    if args.frozen:
        policy=json.loads((args.frozen/'policy.json').read_text())
        all_plans=torch.load(args.frozen/'plans.pt',map_location='cpu',weights_only=True)
        names={policy['selected'],policy['control'],policy['random_control']}
        plans=[p for p in all_plans if p['name'] in names]
    else:
        scores=torch.load(CAMPAIGN/'calibration/scores.pt',map_location='cpu',weights_only=True)['scores']
        plans=[plan(name,[9216]*5,scores[name]) for name in ('front192','uniform192','random192','front768','uniform768','random768')]
    torch.save(plans,args.out/'plans.pt')
    for cfg in plans:sizes['packed_ffn_bytes'][cfg['name']]=install_channels(h,cfg)
    runner=CampaignRunner(h,.75,5,[2]);runner.capture('w75',1);runner.capture('r02',1)
    methods=dict(ar={},uniform75=dict(action='w75',k=2),r02=dict(action='r02',k=2))
    for cfg in plans:
        runner.capture(cfg['name'],1);methods[cfg['name']]=dict(action=cfg['name'],k=2)
    dump(args.out/'metadata.json',dict(metadata(),**sizes,setup_seconds=time.monotonic()-started))
    if not args.frozen:
        scout=[r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
        screen=evaluate(h,runner,scout,methods,args.out,'screen',1)
        chosen=max(('uniform192','uniform768'),key=lambda n:screen[n]['vs_uniform75']['speedup'])
        budget=chosen.removeprefix('uniform')
        policy=dict(selected=chosen,control='front'+budget,random_control='random'+budget,frozen_at=time.time(),test_opened=False)
    dump(args.out/'policy.json',policy);dump(args.out/'methods.json',methods)
    summary=evaluate(h,runner,data['validation'],methods,args.out)
    rows=[json.loads(x) for x in (args.out/'validation.jsonl').read_text().splitlines()]
    matched=summarize(rows,methods,baseline=policy['control']);dump(args.out/'matched_summary.json',matched)
    m=matched[policy['selected']]['vs_'+policy['control']];chosen=summary[policy['selected']]
    passed=m['latency_reduction']>=.02 and m['speedup_ci95'][0]>1 and chosen['vs_uniform75']['speedup_ci95'][0]>1 and chosen['vs_r02']['speedup_ci95'][0]>1
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-started,matched_primary=m,
        passed=passed,selected=policy['selected'],peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    print('GATE',passed,policy['selected'],json.dumps(m),flush=True)


if __name__=='__main__':main()
