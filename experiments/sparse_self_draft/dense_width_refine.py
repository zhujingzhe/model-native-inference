"""Pre-test follow-up: isolate late W8 and gate a measured cheaper draft head."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import time

import torch

from dense_width_explore import install_policy, paired_run, summaries, release_policy
from decode_attention import install_attention
from probe import Probe, dump
from runtime_followup import GraphRunner
from runtime_kernels import install_norms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--head', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(129)
    started = time.monotonic()
    prior = json.loads((args.source/'frozen_policy.json').read_text())
    data = json.loads((args.source/'dataset.json').read_text())
    incumbent = prior['incumbent']
    configs = [incumbent]
    if prior['chosen']['name'] != 'incumbent':
        configs.append(prior['chosen'])
    late = copy.deepcopy(incumbent)
    late.update(name='incumbent_late_w8', full_layers=[])
    late['blocks'][30:] = [list(range(48)) for _ in range(6)]
    configs.append(late)
    if args.head:
        for base in [prior['chosen'], late]:
            cfg = copy.deepcopy(base)
            cfg.update(name=base['name']+'_head8', head_bits=8)
            if cfg['name'] not in {c['name'] for c in configs}:
                configs.append(cfg)
    dump(args.out/'dataset.json', dict(validation=data['validation']))
    dump(args.out/'declared_candidates.json', configs)
    h = Probe('/data1/hf_models/Qwen3-8B')
    for handle in h.handles:
        handle.remove()
    h.handles=[]
    install_norms(h); install_attention(h)
    if args.head:
        from draft_head_probe import install_draft_head
        install_draft_head(h, actions={c['name'] for c in configs if c.get('head_bits')==8})
    install_policy(h, incumbent)
    h.width_bank['base']=h.width_bank['incumbent']; h.width_bank[5]=h.width_bank['incumbent']
    runner = GraphRunner(h,.75,5,[2])
    runner.graphs['incumbent',1]=runner.graphs['base',1]
    runner.outputs['incumbent',1]=runner.outputs['base',1]
    reference = runner.generate(h.ids(data['validation'][0]['prompt']),64)['tokens']
    results=[]
    for cfg in configs:
        if cfg['name']!='incumbent':
            install_policy(h,cfg); runner.capture(cfg['name'],1)
        assert runner.generate(h.ids(data['validation'][0]['prompt']),64)['tokens']==reference
        records=paired_run(h,runner,data['validation'],cfg,repeats=3)
        result=dict(policy=cfg,summary=summaries(records),records=records)
        results.append(result); dump(args.out/'validation.json',results)
        print('REFINE '+cfg['name']+' '+json.dumps(result['summary']['overall']),flush=True)
        if cfg['name']!='incumbent':
            release_policy(h,runner,cfg['name'])
    winner=max(results,key=lambda r:r['summary']['overall']['speedup'])
    dump(args.out/'frozen_policy.json',dict(chosen=winner['policy'],incumbent=incumbent,
         selection='Second-stage validation only; highest paired net speedup on same16 validation prompts, 3 repeats',
         source=str(args.source),candidates=[c['name'] for c in configs],chosen_validation=winner['summary']))
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-started,
         code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         code_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
    print('FROZEN '+winner['policy']['name'],flush=True)


if __name__=='__main__':
    main()
