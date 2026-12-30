"""Bounded layer-group budget experiment with fixed activation ranks and K2."""
import argparse
from collections import defaultdict
import gc
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np
import torch

from decode_attention import install_attention
from dense_width_explore import summaries
from draft_head_probe import install_draft_head
from neuron_mask_explore import install_channels, public_plan, rank_channels, release
from probe import DATASETS, MANIFEST, Probe, dump
from runtime_followup import GraphRunner
from runtime_kernels import install_norms


def plan(name, groups, scores, last=12288):
    counts = [n for n in groups for _ in range(6)] + [last]*6
    return dict(name=name, groups=groups, counts=counts,
                channels=rank_channels(scores, counts), method='fixed_activation_ranking')


def sample_validation(h, count=8):
    sources = sorted(Path('results').glob('*/dataset.json'))
    keys, texts = set(), set()
    for path in sources:
        for rows in json.loads(path.read_text()).values():
            if not isinstance(rows, list):
                continue
            for r in rows:
                keys.add((r['dataset'], str(r['source_id'])))
                texts.add(' '.join(r['prompt'].split()).casefold())
    data, pool = [], json.loads(MANIFEST.read_text())['validation']
    for di, domain in enumerate(DATASETS):
        candidates = [r for r in pool if r['dataset']==domain]
        random.Random(2026093002+di).shuffle(candidates)
        chosen = []
        for r in candidates:
            key = (domain, str(r['source_id']))
            text = ' '.join(r['prompt'].split()).casefold()
            if key in keys or text in texts or h.ids(r['prompt']).shape[1]>384:
                continue
            chosen.append(dict(r, id=f'validation:{domain}:{r["source_id"]}', split='validation'))
            keys.add(key); texts.add(text)
            if len(chosen)==count:
                break
        assert len(chosen)==count, (domain, len(chosen))
        data.extend(chosen)
    return dict(validation=data), [str(p) for p in sources]


def acceptance(records, key='result'):
    rows = [r[key] for r in records]
    rounds = sum(r['rounds'] for r in rows)
    bonus = sum(r['bonus'] for r in rows)
    accepted = sum(r['accepted'] for r in rows)
    first = accepted-bonus
    assert rounds >= first >= bonus >= 0
    return dict(rounds=rounds, attempted=rounds*2, accepted=accepted, bonus=bonus,
                first_reject=rounds-first, second_reject=first-bonus,
                a1=first/rounds, conditional_a2=bonus/first if first else None,
                s2=bonus/rounds, mean_committed=1+accepted/rounds,
                tail=sum(r['tail'] for r in rows))


@torch.inference_mode()
def paired(h, runner, rows, action, repeats, stream, phase):
    records = []
    for i, row in enumerate(rows):
        ids = h.ids(row['prompt'])
        methods = [('ar', 'full'), ('baseline', 'uniform75'), ('result', action)]
        for _, name in methods:
            runner.generate(ids, 64, action=name, k=0 if name=='full' else 2)
        for repeat in range(repeats):
            offset = (i+repeat)%3
            outputs = {}
            for label, name in methods[offset:]+methods[:offset]:
                outputs[label] = runner.generate(ids, 64, action=name, k=0 if name=='full' else 2)
            for value in outputs.values():
                if value['rounds']:
                    assert value['accepted']+value['rounds']+value['tail']==63
            record = dict(id=row['id'], dataset=row['dataset'], repeat=repeat,
                          phase=phase, candidate=action, **outputs)
            records.append(record)
            stream.write(json.dumps(record)+'\n'); stream.flush()
    return records


@torch.inference_mode()
def micro(runner, ids, action, q=1):
    runner.prefill(ids)
    prefix = ids.shape[1]
    seed = runner.token.clone()
    if q==3:
        parts = [seed]
        for _ in range(2):
            parts.append(runner.replay('full', 1).clone())
        runner.inputs[3].copy_(torch.cat(parts, 1))
    def call():
        runner.start.fill_(prefix)
        if q==1:
            runner.token.copy_(seed)
        runner.replay(action, q)
    for _ in range(5):
        call()
    values = []
    for _ in range(3):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):
            call()
        b.record(); b.synchronize()
        values.append(a.elapsed_time(b)/20)
    return dict(trials_ms=values, median_ms=float(np.median(values)), prefix_tokens=prefix,
                note='GPU events, fixed input/prefix, includes cursor/input reset kernels')


def evaluate(h, runner, rows, p, repeats, stream, phase):
    began = time.monotonic()
    size = install_channels(h, p)
    runner.capture(p['name'], 1)
    setup = time.monotonic()-began
    ids = h.ids(rows[0]['prompt'])
    cost = micro(runner, ids, p['name'])
    baseline_cost = micro(runner, ids, 'uniform75')
    records = paired(h, runner, rows, p['name'], repeats, stream, phase)
    result = dict(policy=public_plan(p), ffn_bytes=size, setup_seconds=setup,
                  draft_cost=cost, uniform75_draft_cost=baseline_cost,
                  draft_cost_ratio=cost['median_ms']/baseline_cost['median_ms'],
                  vs_uniform75=summaries(records),
                  vs_ar=summaries([dict(r, baseline=r['ar']) for r in records]),
                  acceptance=acceptance(records), baseline_acceptance=acceptance(records, 'baseline'),
                  allocated_gib=torch.cuda.memory_allocated()/2**30,
                  reserved_gib=torch.cuda.memory_reserved()/2**30)
    release(h, runner, p['name'])
    print(phase, p['name'], json.dumps(dict(
        ms=result['vs_uniform75']['overall']['spec_ms_per_token'],
        speedup=result['vs_uniform75']['overall']['speedup'],
        cost_ratio=result['draft_cost_ratio'], committed=result['acceptance']['mean_committed'])),flush=True)
    return result


def combinations(screen, scores, verify_ms):
    base = next(r for r in screen if r['policy']['name']=='uniform75_repeat')
    base_c = base['acceptance']['mean_committed']
    base_t = base['draft_cost']['median_ms']
    by_name = {r['policy']['name']:r for r in screen}
    predicted = []
    for up, down in itertools.permutations(range(5), 2):
        hi, lo = by_name[f'g{up}_wide'], by_name[f'g{down}_narrow']
        c = hi['acceptance']['mean_committed']+lo['acceptance']['mean_committed']-base_c
        # Normalize each measured marginal to its adjacent baseline to reduce drift.
        ratio = hi['draft_cost_ratio']+lo['draft_cost_ratio']-1
        # Common q3 cost cancels only in comparing same-cost assignments.
        score = c / (2*base_t*ratio + verify_ms)
        predicted.append(dict(up=up, down=down, predicted_committed=c,
                              predicted_draft_ratio=ratio, predicted_objective=score))
    predicted.sort(key=lambda r:r['predicted_objective'], reverse=True)
    plans = []
    for i, pair in enumerate(predicted[:3]):
        widths = [9216]*5; widths[pair['up']]=10752; widths[pair['down']]=7680
        p = plan(f'pair{i}_up{pair["up"]}_down{pair["down"]}', widths, scores)
        p['prediction'] = pair; plans.append(p)
    rng = random.Random(93002)
    remaining = [r for r in predicted if (r['up'],r['down']) not in
                 {(p['prediction']['up'],p['prediction']['down']) for p in plans}]
    pair = rng.choice(remaining)
    widths = [9216]*5; widths[pair['up']]=10752; widths[pair['down']]=7680
    plans.append(plan('random_same_budget', widths, scores))
    # Training-only retained activation mass; enumerate just the same 20 group pairs.
    ranked = scores[:30].sort(dim=1, descending=True).values
    mass = {n:ranked[:, :n].sum(1).reshape(5,6).sum(1) for n in (7680,9216,10752)}
    up,down = max(itertools.permutations(range(5),2),key=lambda pair:
        float(mass[10752][pair[0]]-mass[9216][pair[0]] +
              mass[7680][pair[1]]-mass[9216][pair[1]]))
    widths = [9216]*5; widths[up]=10752; widths[down]=7680
    plans.append(plan('global_activation_mass', widths, scores))
    return plans, predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--dataset', type=Path,
                        help='Explicit saved validation manifest for exact screening reproduction; not new data')
    args = parser.parse_args()
    gate = json.loads(Path('results/r00_audit_20260930/completion.json').read_text())
    assert gate['state_checks_passed']
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out/'roadmap_r02.py')
    shutil.copy2('ROADMAP_EXPERIMENT_PROTOCOL.md', args.out/'PROTOCOL.md')
    torch.set_num_threads(4); torch.manual_seed(93002)
    began = time.monotonic()
    scores = torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']['activation']
    h = Probe('/data1/hf_models/Qwen3-8B')
    install_norms(h); install_attention(h)
    head_bytes = install_draft_head(h)
    baseline = plan('uniform75', [9216]*5, scores)
    size = install_channels(h, baseline)
    h.neuron_bank['base'] = h.neuron_bank['uniform75']
    h.neuron_bank[5] = h.neuron_bank['uniform75']
    runner = GraphRunner(h, .75, 5, [2])
    runner.graphs['uniform75',1] = runner.graphs['base',1]
    runner.outputs['uniform75',1] = runner.outputs['base',1]
    if args.frozen:
        data = json.loads((args.frozen/'dataset.json').read_text())
        policy = json.loads((args.frozen/'policy.json').read_text())
        chosen = torch.load(args.frozen/'chosen.pt',map_location='cpu',weights_only=True)
        excluded = ['reuses frozen validation prompts for independent-process replication']
    elif args.dataset:
        data = json.loads(args.dataset.read_text())
        assert len(data['validation'])==32
        excluded = [f'explicit reuse of saved validation: {args.dataset}']
    else:
        data, excluded = sample_validation(h)
    dump(args.out/'dataset.json', data)
    dump(args.out/'sampling.json', dict(seed=2026093002, excluded_manifests=excluded))
    dump(args.out/'metadata.json',dict(
        command=os.sys.argv, code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        code_status=subprocess.check_output(['git','status','--short'],text=True),
        torch=torch.__version__, cuda=torch.version.cuda,
        gpu_before=subprocess.check_output(['nvidia-smi'],text=True), cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
        model='/data1/hf_models/Qwen3-8B', dtype='BF16 target / W8 FFN and head draft',
        tokens=64, d_tokens=63, ignore_eos=True, k=2, baseline_ffn_bytes=size,
        head_bytes=head_bytes, scores_source='results/neuron_calibration/scores.pt',
        calibration_positions=192, strict_greedy_equivalence=False,
        warmups_per_prompt_per_method=1, repeats_validation=3))
    rows = data['validation']
    scout = [r for d in DATASETS for r in [r for r in rows if r['dataset']==d][:2]]
    ids = h.ids(scout[0]['prompt'])
    costs = {f'target_q{q}':micro(runner, ids, 'full', q) for q in (1,3)}
    dump(args.out/'target_costs.json', costs)
    controls = [plan('uniform625', [7680]*5, scores),
                plan('uniform875', [10752]*5, scores),
                plan('all36_75', [9216]*5, scores, last=9216)]
    if not args.frozen:
        marginal = [plan('uniform75_repeat', [9216]*5, scores)]
        for group in range(5):
            for label,width in [('narrow',7680),('wide',10752)]:
                widths = [9216]*5; widths[group]=width
                marginal.append(plan(f'g{group}_{label}', widths, scores))
        dump(args.out/'declared_marginals.json', [public_plan(p) for p in marginal+controls])
        screen = []
        with (args.out/'screen.jsonl').open('w') as stream:
            for p in marginal:
                screen.append(evaluate(h,runner,scout,p,1,stream,'marginal'))
                dump(args.out/'screen_summary.json', screen)
            combos, predictions = combinations(screen,scores,costs['target_q3']['median_ms'])
            dump(args.out/'predictions.json', predictions)
            dump(args.out/'declared_combinations.json', [public_plan(p) for p in combos])
            for p in combos+controls:
                screen.append(evaluate(h,runner,scout,p,1,stream,'combined'))
                dump(args.out/'screen_summary.json', screen)
        eligible = [r for r in screen if r['policy']['name'].startswith('pair') and abs(r['draft_cost_ratio']-1)<=.02]
        # Preserve the best pair for falsification even when no candidate matches time.
        pool = eligible or [r for r in screen if r['policy']['name'].startswith('pair')]
        winner = max(pool, key=lambda r:r['vs_uniform75']['overall']['speedup'])
        chosen = next(p for p in combos if p['name']==winner['policy']['name'])
        policy = dict(chosen=public_plan(chosen), frozen_at=time.time(),
                      selection='8-prompt screening, best measured pair within 2% draft cost when available',
                      matching_candidate_available=bool(eligible), test_opened=False)
        torch.save(chosen,args.out/'chosen.pt')
        dump(args.out/'policy.json',policy)
        # Both allocation controls must survive into validation, irrespective of screening rank.
        controls += [p for p in combos if p['name'] in ('random_same_budget','global_activation_mass')]
    else:
        dump(args.out/'policy.json',policy)
        controls = []
    validation = []
    with (args.out/'validation.jsonl').open('w') as stream:
        for p in [chosen]+controls:
            validation.append(evaluate(h,runner,rows,p,3,stream,'validation'))
            dump(args.out/'validation_summary.json', validation)
    install_channels(h,chosen); runner.capture(chosen['name'],1)
    profiles = []
    for d in DATASETS:
        row = next(r for r in rows if r['dataset']==d)
        for action in ('uniform75',chosen['name']):
            profiles.append(dict(id=row['id'],dataset=d,action=action,
                result=runner.generate(h.ids(row['prompt']),64,action=action,k=2,profile=True)))
    dump(args.out/'stage_profiles.json',profiles)
    primary = validation[0]
    stats = primary['vs_uniform75']['overall']
    passed = stats['latency_reduction']>=.02 and stats['speedup_ci95'][0]>1 and abs(primary['draft_cost_ratio']-1)<=.02
    dump(args.out/'completion.json',dict(status='complete',primary_validation_gate=passed,
        seconds=time.monotonic()-began,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu_after=subprocess.check_output(['nvidia-smi'],text=True),
        note='Validation only. Expansion also requires passing independent-process replication.'))


if __name__=='__main__':
    main()
