"""R01 frozen mixed-state calibration, matched position/failure controls."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch

from neuron_mask_explore import install_channels,release
from probe import DATASETS,dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata,setup_dense,summarize


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    for f in (__file__,'roadmap_long_common.py','roadmap_long_mixed_scores.py'):shutil.copy2(f,args.out/Path(f).name)
    dump(args.out/'design.json',dict(training='same mixed states; front/uniform/random192/768 on24 prompts; failure-neighborhood192 vs nearest non-neighborhood positions on same20 eligible prompts',
        select='8 development prompts select one of uniform192/uniform768/failure192; freeze before32-prompt validation',
        primary='selected vs same-count front or matched non-neighborhood; >=2% D reduction with CI>1 and CI>1 vs current w75/R02',
        scope='Within-state distribution comparison; not a claim that native and mixed trajectories match numerically. Failure budget768 unavailable without duplicating observations.',
        kernel='same widths, W8 FFN/head, K2, full BF16 target'))
    h,sizes=setup_dense();plans=torch.load(CAMPAIGN/'mixed_scores/scores.pt',map_location='cpu',weights_only=True)['plans']
    methods=dict(ar={},uniform75=dict(action='w75',k=2),r02=dict(action='r02',k=2))
    for cfg in plans:
        sizes['packed_ffn_bytes'][cfg['name']]=install_channels(h,cfg);methods[cfg['name']]=dict(action=cfg['name'],k=2)
    runner=CampaignRunner(h,.75,5,[2]);runner.capture('w75',1);runner.capture('r02',1)
    for cfg in plans:runner.capture(cfg['name'],1)
    data=json.loads((CAMPAIGN/'dataset.json').read_text());scout=[r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
    screen=evaluate(h,runner,scout,methods,args.out,'screen',1)
    candidates=[n for n in methods if 'uniform' in n and n.startswith('mixed_') or n.startswith('mixed_failure')]
    selected=max(candidates,key=lambda n:screen[n]['vs_uniform75']['speedup'])
    control=selected.replace('uniform','front').replace('failure','matched')
    random_control=selected.replace('uniform','random') if 'uniform' in selected else control
    policy=dict(selected=selected,control=control,random_control=random_control,frozen_at=time.time(),test_opened=False)
    dump(args.out/'policy.json',policy);keep={'ar','uniform75','r02',selected,control,random_control}
    for cfg in plans:
        if cfg['name'] not in keep:release(h,runner,cfg['name'])
    methods={k:v for k,v in methods.items() if k in keep};dump(args.out/'methods.json',methods)
    dump(args.out/'metadata.json',dict(metadata(),**sizes))
    summary=evaluate(h,runner,data['validation'],methods,args.out)
    records=[json.loads(x) for x in (args.out/'validation.jsonl').read_text().splitlines()]
    matched=summarize(records,methods,baseline=control);dump(args.out/'matched_summary.json',matched)
    primary=matched[selected]['vs_'+control]
    passed=primary['latency_reduction']>=.02 and primary['speedup_ci95'][0]>1 and all(summary[selected]['vs_'+r]['speedup_ci95'][0]>1 for r in ('uniform75','r02'))
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-started,policy=policy,passed=passed,primary=primary))
    print('MIXED_GATE',passed,selected,primary,flush=True)


if __name__=='__main__':main()
