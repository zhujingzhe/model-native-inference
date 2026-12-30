"""Bounded W8 width exploration; target and shared kernels stay unchanged."""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import random
import subprocess
import time
import types

import numpy as np
import torch

from probe import DATASETS, MANIFEST, Probe, dump
from runtime_followup import GraphRunner
from runtime_analyze import paired_summary
from quant_draft import pack
from expert_kernels import execute_experts
from runtime_kernels import install_norms
from decode_attention import install_attention


def choose_blocks(scores, counts):
    assert len(scores) == len(counts)
    assert all(1 <= count <= len(row) for row, count in zip(scores, counts))
    return [sorted(np.argsort(row, kind='stable')[-count:].tolist())
            for row, count in zip(scores, counts)]


def policy(name, blocks, full_layers):
    assert len(blocks) == 36
    assert all(len(b) > 0 and len(set(b)) == len(b) and min(b) >= 0 and max(b) < 48 for b in blocks)
    return dict(name=name, blocks=blocks, full_layers=full_layers, bits=8, k=2)


def fresh_selection_data(h):
    used_keys, used_text = set(), set()
    sources = sorted((Path(__file__).parent/'results').glob('*/dataset.json'))
    for path in sources:
        for rows in json.loads(path.read_text()).values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                used_keys.add((row['dataset'], row['source_id']))
                used_text.add(' '.join(row['prompt'].split()).casefold())
    data = {}
    pool = json.loads(MANIFEST.read_text())
    for split, count in [('train', 6), ('validation', 4)]:
        data[split] = []
        for di, dataset in enumerate(DATASETS):
            candidates = [r for r in pool[split] if r['dataset'] == dataset]
            random.Random(2026092961+di+(100 if split == 'validation' else 0)).shuffle(candidates)
            selected = []
            for row in candidates:
                key = (row['dataset'], row['source_id'])
                text = ' '.join(row['prompt'].split()).casefold()
                if key in used_keys or text in used_text or h.ids(row['prompt']).shape[1] > 384:
                    continue
                selected.append(dict(row, id=f'{split}:{dataset}:{row["source_id"]}', split=split))
                used_keys.add(key); used_text.add(text)
                if len(selected) == count:
                    break
            assert len(selected) == count, (split, dataset, len(selected))
            data[split].extend(selected)
    return data, [str(p) for p in sources]


@torch.inference_mode()
def calibrate(h, rows):
    """Training-only activation and activation-times-down-column-norm scores."""
    sums = torch.zeros(2, h.n, 48, device='cuda', dtype=torch.float32)
    counts = [0]*h.n
    handles = []
    for li, layer in enumerate(h.body.layers):
        norms = layer.mlp.down_proj.weight.float().norm(dim=0)
        def hook(module, args, _li=li, _norms=norms):
            if not h.capture:
                return
            a = args[0].reshape(-1, args[0].shape[-1])[-1].float().abs()
            sums[0, _li].add_(a.reshape(48, 256).mean(-1))
            sums[1, _li].add_((a*_norms).reshape(48, 256).mean(-1))
            counts[_li] += 1
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
    for i, row in enumerate(rows):
        h.teacher(h.ids(row['prompt']), 24, record=True)
        print(f'calibration {i+1}/{len(rows)}', flush=True)
    for handle in handles:
        handle.remove()
    assert len(set(counts)) == 1 and counts[0] > 0
    return dict(activation=(sums[0]/counts[0]).cpu().tolist(),
                weighted=(sums[1]/counts[0]).cpu().tolist(), tokens=counts[0],
                note='A weight-informed magnitude proxy, not causal importance.')


def candidates(scores):
    old = json.loads(Path('results/dense_main/masks.json').read_text())['keep_blocks']['0.75']
    legacy = [old[str(li)] for li in range(36)]
    rescue = list(range(30, 36))
    result = [policy('incumbent', legacy, rescue)]
    for name, score, counts, full in [
        ('activation75', 'activation', [36]*36, rescue),
        ('weighted75', 'weighted', [36]*36, rescue),
        ('weighted625', 'weighted', [30]*36, rescue),
        ('weighted50', 'weighted', [24]*36, rescue),
        ('weighted75_no_rescue', 'weighted', [36]*36, []),
        ('weighted75_wide_late', 'weighted', [36]*30+[48]*6, []),
        ('weighted_early50', 'weighted', [24]*12+[36]*24, rescue),
        ('weighted_late875', 'weighted', [30]*24+[42]*6+[48]*6, rescue),
    ]:
        result.append(policy(name, choose_blocks(scores[score], counts), full))
    return result


@torch.inference_mode()
def install_policy(h, cfg):
    if not hasattr(h, 'width_bank'):
        h.width_bank = {}
        for li, layer in enumerate(h.body.layers):
            m = layer.mlp
            native = types.MethodType(type(m).forward, m)
            ids = torch.zeros(1, 1, device='cuda', dtype=torch.long)
            weights = torch.ones(1, 1, device='cuda', dtype=torch.bfloat16)
            def forward(module, x, _li=li, _native=native, _ids=ids, _weights=weights):
                if h.action == 'full':
                    return _native(x)
                selected = h.width_bank[h.action]
                if _li in selected['full_layers']:
                    return _native(x)
                assert x.numel() == x.shape[-1]
                return execute_experts(x.reshape(1, -1), _ids, _weights,
                                       **selected['packed'][_li]).reshape_as(x)
            m.forward = types.MethodType(forward, m)
    assert cfg['bits'] == 8 and len(cfg['blocks']) == h.n
    packed, size = [], 0
    for li, layer in enumerate(h.body.layers):
        if li in cfg['full_layers']:
            packed.append(None)
            continue
        m = layer.mlp
        indices = torch.tensor([256*b+c for b in cfg['blocks'][li] for c in range(256)], device='cuda')
        gate_up = torch.cat([m.gate_proj.weight[indices], m.up_proj.weight[indices]], 0)[None].contiguous()
        down = m.down_proj.weight[:, indices][None].contiguous()
        item = pack(gate_up, down, 8)
        size += sum(t.numel()*t.element_size() for t in item.values() if isinstance(t, torch.Tensor))
        packed.append(item)
    h.width_bank[cfg['name']] = dict(packed=packed, full_layers=set(cfg['full_layers']))
    return size


def release_policy(h, runner, name):
    runner.graphs.pop((name, 1), None)
    runner.outputs.pop((name, 1), None)
    h.width_bank.pop(name)
    gc.collect()


def summaries(records, result_key='result'):
    grouped = defaultdict(list)
    for r in records:
        grouped[r['id']].append(r)
    rows = []
    for key, rs in grouped.items():
        rows.append(dict(id=key, dataset=rs[0]['dataset'], d_tokens=rs[0]['baseline']['d_tokens'],
            baseline_ms=float(np.median([r['baseline']['decode_ms'] for r in rs])),
            spec_ms=float(np.median([r[result_key]['decode_ms'] for r in rs])),
            equal=all(r['baseline']['tokens'] == r[result_key]['tokens'] for r in rs),
            baseline_repeat_stable=all(r['baseline']['tokens'] == rs[0]['baseline']['tokens'] for r in rs),
            spec_repeat_stable=all(r[result_key]['tokens'] == rs[0][result_key]['tokens'] for r in rs)))
    rounds = sum(r[result_key]['rounds'] for r in records)
    return dict(overall=paired_summary(rows), by_dataset={d:paired_summary([r for r in rows if r['dataset']==d]) for d in DATASETS},
                mean_committed=1+sum(r[result_key]['accepted'] for r in records)/rounds,
                per_prompt=rows)


@torch.inference_mode()
def paired_run(h, runner, rows, cfg, repeats=1):
    records = []
    for i, row in enumerate(rows):
        ids = h.ids(row['prompt'])
        runner.generate(ids, 64)
        runner.generate(ids, 64, action=cfg['name'], k=2)
        for repeat in range(repeats):
            outputs = {}
            for label in (('baseline', 'result') if (i+repeat)%2==0 else ('result', 'baseline')):
                outputs[label] = runner.generate(ids, 64, **({} if label=='baseline' else dict(action=cfg['name'], k=2)))
            records.append(dict(id=row['id'], dataset=row['dataset'], repeat=repeat, **outputs))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--dataset', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(129)
    started = time.monotonic()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    h = Probe('/data1/hf_models/Qwen3-8B')
    if args.frozen:
        frozen = json.loads(args.frozen.read_text())
        configs = [frozen['incumbent'], frozen['chosen']]
        data = json.loads(args.dataset.read_text())
    else:
        data, excluded = fresh_selection_data(h)
        dump(args.out/'dataset.json', data)
        dump(args.out/'sampling.json', dict(excluded_manifests=excluded))
        scores = calibrate(h, data['train'])
        dump(args.out/'calibration.json', scores)
        configs = candidates(scores)
    for handle in h.handles:
        handle.remove()
    h.handles = []
    install_norms(h); install_attention(h)
    head_actions = {c['name'] for c in configs if c.get('head_bits') == 8}
    if head_actions:
        from draft_head_probe import install_draft_head
        install_draft_head(h, actions=head_actions)
    draft_bytes = install_policy(h, configs[0])
    h.width_bank['base'] = h.width_bank[configs[0]['name']]
    h.width_bank[5] = h.width_bank[configs[0]['name']]
    runner = GraphRunner(h, .75, 5, [2])
    runner.graphs[configs[0]['name'], 1] = runner.graphs['base', 1]
    runner.outputs[configs[0]['name'], 1] = runner.outputs['base', 1]
    dump(args.out/'dataset.json', data)
    dump(args.out/'metadata.json', dict(model='/data1/hf_models/Qwen3-8B', code_revision=revision, code_dirty=dirty,
        source_frozen=str(args.frozen), tokens=64, max_cache=512, k=2, target_bits=16, draft_bits=8,
        fused_norms=True, fast_attention=True, initial_draft_bytes=draft_bytes,
        draft_head_w8_actions=sorted(head_actions),
        note='Same target/runtime as engineering V3; calibration is a magnitude proxy, not a causal claim.'))
    # Full graph must remain unchanged when selecting/repacking draft policies.
    ids = h.ids(data['validation'][0]['prompt'])
    target_reference = runner.generate(ids, 64)['tokens']
    eager_reference = runner.generate(ids, 64, eager=True)['tokens']
    assert target_reference == eager_reference
    if not args.frozen:
        scout_rows = [r for d in DATASETS for r in [x for x in data['validation'] if x['dataset']==d][:2]]
        screen = []
        for cfg in configs:
            if cfg['name'] != 'incumbent':
                draft_bytes = install_policy(h, cfg)
                runner.capture(cfg['name'], 1)
            assert runner.generate(ids, 64)['tokens'] == target_reference
            records = paired_run(h, runner, scout_rows, cfg)
            result = dict(policy=cfg, summary=summaries(records), records=records, draft_bytes=draft_bytes)
            screen.append(result)
            dump(args.out/'screen.json', screen)
            print('SCREEN '+cfg['name']+' '+json.dumps(result['summary']['overall']), flush=True)
            if cfg['name'] != 'incumbent':
                release_policy(h, runner, cfg['name'])
        top = sorted(screen, key=lambda r:r['summary']['overall']['speedup'], reverse=True)[:2]
        names = {'incumbent', *[r['policy']['name'] for r in top]}
        final = []
        for cfg in [c for c in configs if c['name'] in names]:
            if cfg['name'] != 'incumbent':
                install_policy(h, cfg); runner.capture(cfg['name'], 1)
            records = paired_run(h, runner, data['validation'], cfg, repeats=3)
            result = dict(policy=cfg, summary=summaries(records), records=records)
            final.append(result); dump(args.out/'validation.json', final)
            print('VALIDATION '+cfg['name']+' '+json.dumps(result['summary']['overall']), flush=True)
            if cfg['name'] != 'incumbent':
                release_policy(h, runner, cfg['name'])
        winner = max(final, key=lambda r:r['summary']['overall']['speedup'])
        dump(args.out/'frozen_policy.json', dict(chosen=winner['policy'], incumbent=configs[0],
             selection='highest paired net speedup on 16 validation prompts, 3 repeats, K2 fixed',
             screen_candidates=[c['name'] for c in configs], chosen_validation=winner['summary']))
        print('FROZEN '+winner['policy']['name'], flush=True)
    else:
        chosen = configs[1]
        if chosen['name'] != 'incumbent':
            install_policy(h, chosen); runner.capture(chosen['name'], 1)
        assert runner.generate(ids, 64)['tokens'] == target_reference
        dump(args.out/'frozen_policy.json', frozen)
        records = []
        with (args.out/'test.jsonl').open('w') as stream:
            for i, row in enumerate(data['test']):
                ids = h.ids(row['prompt'])
                methods = [('baseline', 'full'), ('incumbent', 'incumbent'), ('result', chosen['name'])]
                for _, action in methods:
                    runner.generate(ids, 64, action=action, k=0 if action=='full' else 2)
                for repeat in range(3):
                    outputs = {}
                    offset = (i+repeat)%3
                    for label, action in methods[offset:]+methods[:offset]:
                        outputs[label] = runner.generate(ids, 64, action=action, k=0 if action=='full' else 2)
                    record = dict(id=row['id'], dataset=row['dataset'], repeat=repeat, **outputs)
                    records.append(record); stream.write(json.dumps(record)+'\n'); stream.flush()
                print(f'test {i+1}/{len(data["test"])}', flush=True)
        summary = dict(chosen=summaries(records), incumbent=summaries(records, 'incumbent'))
        # Paired new/old spec comparison; shares prompt medians/bootstrap strata.
        improvement = [dict(r, baseline=r['incumbent']) for r in records]
        summary['chosen_vs_incumbent'] = summaries(improvement)
        dump(args.out/'summary.json', summary)
        print('TEST SUMMARY '+json.dumps({k:v['overall'] for k,v in summary.items()}), flush=True)
        profiles = []
        for d in DATASETS:
            row = next(r for r in data['validation'] if r['dataset']==d)
            profiles.append(dict(dataset=d, result=runner.generate(h.ids(row['prompt']),64, action=chosen['name'],k=2,profile=True)))
        dump(args.out/'stage_profiles.json', profiles)
        from exploration_eval import generate_eos, eos_prompt_summary, score_gsm8k
        eos_records = []
        for i, row in enumerate(data['test']):
            ids = h.ids(row['prompt'])
            # 120 tokens accommodates every <=384-token prompt in cache 512.
            n = 120
            for repeat in range(2):
                outputs = {}
                for label in (('baseline','result') if (i+repeat)%2==0 else ('result','baseline')):
                    outputs[label] = generate_eos(runner, ids, n=n, action='full' if label=='baseline' else chosen['name'], k=0 if label=='baseline' else 2)
                eos_records.append(dict(id=row['id'],dataset=row['dataset'],repeat=repeat,**outputs))
            print(f'eos {i+1}/{len(data["test"])}', flush=True)
        dump(args.out/'eos_records.json', eos_records)
        dump(args.out/'eos_summary.json', eos_prompt_summary(eos_records))
        # Optional post-freeze quality check, never used to choose a policy.
        reference_root = MANIFEST.parents[2]/'multidata_predictor_20260923/data'
        reference_path = reference_root/'gsm_test.jsonl'
        if reference_path.exists():
            refs = [json.loads(s) for s in reference_path.read_text().splitlines()]
            quality = []
            test_by_id = {r['id']:r for r in data['test']}
            for record in eos_records:
                if record['dataset'] != 'gsm8k' or record['repeat'] != 0:
                    continue
                row = test_by_id[record['id']]
                split, number = row['source_id'].split(':')
                assert split == 'test'
                ref = refs[int(number)]
                assert ref['question'] == row['prompt']
                scored = dict(id=row['id'])
                for label in ('baseline','result'):
                    output = record[label]
                    decoded = h.tokenizer.decode(output['tokens'], skip_special_tokens=True)
                    scored[label] = dict(text=decoded, **score_gsm8k(dict(row,answer=ref['answer']), decoded, output['eos_present']))
                quality.append(scored)
            dump(args.out/'gsm8k_quality.json', dict(rows=quality, max_new_tokens=120,
                 note='Small post-freeze descriptive check only; capped responses are not completed answers.'))
    dump(args.out/'completion.json', dict(status='complete', mode='test' if args.frozen else 'validation',
        seconds=time.monotonic()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == '__main__':
    main()
