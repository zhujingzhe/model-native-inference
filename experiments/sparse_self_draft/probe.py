"""Frozen-target sparse drafting with matched group rescue counterfactuals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

DATASETS = ('gsm8k', 'mbpp', 'dolly', 'alpaca_zh')
MANIFEST = Path(__file__).resolve().parents[2] / 'experiments/dual_gpu_pipeline/results/mixed_predictor_20260923/data/manifest.json'
RATES = (.5, .75)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def prefix_agreement(draft, target):
    for i, (a, b) in enumerate(zip(draft, target)):
        if a != b:
            return i
    return min(len(draft), len(target))


def committed(accepted, k):
    return min(accepted + 1, k)


def branch_cache(source, length, config):
    cache = DynamicCache(config=config)
    for i, layer in enumerate(source.layers):
        keys, values = layer.keys[..., :length, :], layer.values[..., :length, :]
        cache.layers[i].lazy_initialization(keys, values)
        cache.layers[i].keys, cache.layers[i].values = keys, values
    return cache


def fit_ridge(x, y, reg):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mean, scale = x.mean(0), x.std(0).clip(.01)
    z = np.column_stack([np.ones(len(x)), (x-mean)/scale])
    penalty = np.eye(z.shape[1])*reg
    penalty[0, 0] = 0
    w = np.linalg.solve(z.T@z + penalty, z.T@y)
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist(), regularization=reg)


def predict(policy, x):
    z = np.r_[1., (np.asarray(x)-policy['mean'])/policy['scale']]
    return z @ np.asarray(policy['weights'])


class Probe:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.moe = '30B-A3B' in model_path
        kwargs = dict(dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa', local_files_only=True)
        if self.moe:
            kwargs['experts_implementation'] = 'eager'
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval().requires_grad_(False)
        self.body, self.config = self.model.model, self.model.config
        self.n = len(self.body.layers)
        assert self.n % 6 == 0
        self.action, self.rate, self.capture = 'full', .5, False
        self.live, self.packed, self.keep = {}, {}, {}
        self.handles = []
        gen = torch.Generator(device='cuda').manual_seed(9921)
        self.projection = torch.randn(self.config.hidden_size, 32, generator=gen, device='cuda') / self.config.hidden_size**.5
        for li, layer in enumerate(self.body.layers):
            m = layer.mlp
            original = m.forward
            def wrapped(module, x, _li=li, _original=original):
                if self.action == 'full' or self.action == _li // (self.n//6):
                    return _original(x)
                if self.moe:
                    flat = x.reshape(-1, x.shape[-1])
                    _, weights, selected = module.gate(flat)
                    count = int(selected.shape[-1]*self.rate)
                    return module.experts(flat, selected[:, :count], weights[:, :count]).reshape_as(x)
                gate, up, down = self.packed[self.rate][_li]
                a = module.act_fn(F.linear(x, gate))*F.linear(x, up)
                return F.linear(a, down)
            m.forward = types.MethodType(wrapped, m)
            if self.moe:
                def hook(module, args, output, _li=li):
                    if self.capture:
                        self.live[_li] = output[1][-1].detach().float()
                self.handles.append(m.gate.register_forward_hook(hook))
            else:
                def hook(module, args, _li=li):
                    if self.capture:
                        a = args[0].reshape(-1, args[0].shape[-1])[-1].detach().float()
                        self.live[_li] = a.abs().reshape(-1, 256).mean(-1)
                self.handles.append(m.down_proj.register_forward_pre_hook(hook))

    def ids(self, prompt):
        text = self.tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.cuda()

    def step(self, ids, cache):
        out = self.body(input_ids=ids, past_key_values=cache, use_cache=True)
        return self.model.lm_head(out.last_hidden_state), out.last_hidden_state, out.past_key_values

    @torch.inference_mode()
    def teacher(self, ids, count, record=True):
        self.action, self.capture = 'full', False
        _, _, cache = self.step(ids[:, :-1], None)
        inp, generated, features, activations, probabilities = ids[:, -1:], [], [], [], []
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        for _ in range(count):
            self.capture, self.live = record, {}
            logits, hidden, cache = self.step(inp, cache)
            self.capture = False
            p = logits[0, -1].float().softmax(-1)
            token = int(p.argmax())
            generated.append(token)
            if record:
                top = p.topk(2).values
                feat = torch.cat([hidden[0, -1].float()@self.projection,
                                  top, -(p*p.clamp_min(1e-12).log()).sum().reshape(1)])
                features.append(feat.cpu().tolist())
                activations.append(torch.stack([self.live[i] for i in range(self.n)]).cpu().numpy())
                probabilities.append(p.cpu())
            inp = torch.tensor([[token]], device='cuda')
            if token in eos:
                break
        return dict(ids=ids, tokens=generated, features=features, activations=activations,
                    probabilities=probabilities, cache=cache)

    @torch.inference_mode()
    def prepare_masks(self, rows, count):
        if self.moe:
            return dict(kind='top_router_experts', retained_counts=[4, 6], renormalize=False)
        values = []
        for row in rows:
            trace = self.teacher(self.ids(row['prompt']), count)
            values.extend(trace['activations'])
        means = np.mean(values, axis=0)
        for rate in RATES:
            self.packed[rate], self.keep[rate] = {}, {}
            for li, layer in enumerate(self.body.layers):
                chosen = np.sort(np.argsort(means[li], kind='stable')[-int(len(means[li])*rate):])
                self.keep[rate][li] = chosen.tolist()
                indices = torch.tensor([int(b)*256+c for b in chosen for c in range(256)], device='cuda')
                m = layer.mlp
                self.packed[rate][li] = (m.gate_proj.weight[indices].contiguous(),
                                         m.up_proj.weight[indices].contiguous(),
                                         m.down_proj.weight[:, indices].contiguous())
        return dict(kind='static_activation_ranked_256_channel_blocks', discovery_prompts=[r['id'] for r in rows],
                    keep_blocks={str(k): v for k, v in self.keep.items()})

    def lagged_magnitude(self, acts, rate):
        if self.moe:
            scores = acts[:, int(8*rate):].sum(-1)
        else:
            scores = np.array([np.delete(acts[li], self.keep[rate][li]).mean() for li in range(self.n)])
        return scores.reshape(6, -1).mean(-1).tolist()

    @torch.inference_mode()
    def rollout(self, trace, anchor, action, rate, k):
        ids, tokens = trace['ids'], trace['tokens']
        length = ids.shape[1]-1+anchor
        self.action, self.rate, self.capture = action, rate, False
        torch.cuda.synchronize()
        started = time.perf_counter()
        cache = branch_cache(trace['cache'], length, self.config)
        inp = torch.tensor([[tokens[anchor-1]]], device='cuda')
        draft, first_p = [], None
        for j in range(k):
            logits, _, cache = self.step(inp, cache)
            if j == 0:
                first_logits = logits[0, -1]
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            draft.append(nxt)
            inp = nxt
        torch.cuda.synchronize()
        draft_ms = (time.perf_counter()-started)*1000
        draft_ids = torch.cat(draft, dim=1)
        first_p = first_logits.float().softmax(-1)
        overlap = float(torch.minimum(first_p.cpu(), trace['probabilities'][anchor]).sum())
        self.action = 'full'
        torch.cuda.synchronize()
        started = time.perf_counter()
        verify_cache = branch_cache(trace['cache'], length, self.config)
        verify_ids = torch.cat([torch.tensor([[tokens[anchor-1]]], device='cuda'), draft_ids[:, :-1]], dim=1)
        logits, _, _ = self.step(verify_ids, verify_cache)
        verified = logits.argmax(-1)
        torch.cuda.synchronize()
        verify_ms = (time.perf_counter()-started)*1000
        d, v = draft_ids[0].tolist(), verified[0].tolist()
        accepted = prefix_agreement(d, v)
        native_accepted = prefix_agreement(d, tokens[anchor:anchor+k])
        return dict(action=action, draft=d, verified=v, accepted=accepted, native_accepted=native_accepted,
                    committed=committed(accepted, k), overlap=overlap, draft_ms=draft_ms, verify_ms=verify_ms,
                    total_ms=draft_ms+verify_ms)


def select_data(h, smoke):
    original = json.loads(MANIFEST.read_text())
    data, seen = {}, set()
    counts = dict(train=1 if smoke else 8, validation=1 if smoke else 4, test=1 if smoke else 12)
    for split, n in counts.items():
        rows = []
        for di, dataset in enumerate(DATASETS):
            pool = [r for r in original[split] if r['dataset'] == dataset]
            random.Random(20260929 + di + 100*list(counts).index(split)).shuffle(pool)
            selected = 0
            for r in pool:
                key = ' '.join(r['prompt'].split()).casefold()
                if key in seen or h.ids(r['prompt']).shape[1] > 512:
                    continue
                seen.add(key)
                rows.append(dict(id=f'{split}:{dataset}:{r["source_id"]}', dataset=dataset, split=split,
                                 source_id=r['source_id'], prompt=r['prompt']))
                selected += 1
                if selected == n:
                    break
            assert selected == n
        data[split] = rows
    return data


def choose_action(row, name, frozen):
    options = row['rescues']
    if name == 'oracle':
        return max(range(6), key=lambda a: (options[a]['committed'], options[a]['overlap'], -a))
    if name == 'static':
        return frozen['static_action']
    if name == 'magnitude':
        return int(np.argmax(row['magnitude']))
    if name == 'learned':
        return int(np.argmax(predict(frozen['ridge'], row['features'])))
    if name == 'uniform':
        return row.get('cycle_index', row['ordinal']) % 6
    if name == 'random':
        return random.Random(8800 + row['ordinal']).randrange(6)
    raise ValueError(name)


def policy_score(rows, name, frozen):
    chosen = [r['rescues'][choose_action(r, name, frozen)] for r in rows]
    return sum(r['total_ms'] for r in chosen) / sum(r['committed'] for r in chosen)


def freeze_policies(train, validation):
    candidates = []
    for rate in RATES:
        tr = [r for r in train if r['rate'] == rate]
        va = [r for r in validation if r['rate'] == rate]
        static = max(range(6), key=lambda a: sum(r['rescues'][a]['committed'] for r in tr))
        x = [r['features'] for r in tr]
        y = [[v['committed'] for v in r['rescues']] for r in tr]
        for reg in (.1, 1., 10., 100.):
            choice = dict(rate=rate, static_action=static, ridge=fit_ridge(x, y, reg))
            choice['validation_ms_per_committed'] = policy_score(va, 'learned', choice)
            candidates.append(choice)
    best = min(candidates, key=lambda x: x['validation_ms_per_committed'])
    return dict(**best, selection='minimum validation learned-policy iteration ms per committed token',
                candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--phase', choices=('all', 'trainval', 'test'), default='all')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--policy', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    def log(s):
        print(f'[{time.monotonic()-started:.1f}s] {s}', flush=True)
    torch.set_num_threads(4)
    h = Probe(args.model)
    assert 0 <= args.shard_index < args.shards
    assert args.shards == 1 or (h.moe and args.phase != 'all'), 'Only independent MoE prompt shards are supported'
    assert args.phase != 'test' or args.policy is not None
    log('model loaded')
    data = select_data(h, args.smoke)
    dump(args.out/'dataset.json', data)
    k, count, anchors = (2, 8, [4]) if args.smoke else (4, 24, [4, 12, 20])
    discovery = [r for d in DATASETS for r in [x for x in data['train'] if x['dataset']==d][:2]]
    masks = h.prepare_masks(discovery, count)
    dump(args.out/'masks.json', masks)
    dump(args.out/'metadata.json', dict(model=args.model, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                                      smoke=args.smoke, draft_tokens=k, anchors=anchors, max_new_tokens=count,
                                      source_manifest=str(MANIFEST), protocol='PROTOCOL.md', groups=6,
                                      phase=args.phase, shards=args.shards, shard_index=args.shard_index,
                                      started_unix=time.time()-(time.monotonic()-started)))
    log('masks ready')
    all_rows, ordinal, skipped = {}, 0, []
    frozen = json.loads(args.policy.read_text()) if args.phase == 'test' else None
    if frozen is not None:
        dump(args.out/'frozen_policy.json', frozen)
    splits = ('train', 'validation', 'test') if args.phase == 'all' else (('train', 'validation') if args.phase == 'trainval' else ('test',))
    for split in splits:
        records = []
        with (args.out/f'{split}.jsonl').open('w') as stream:
            for pi, prompt in enumerate(data[split]):
                if pi % args.shards != args.shard_index:
                    continue
                trace = h.teacher(h.ids(prompt['prompt']), count)
                for anchor in anchors:
                    if len(trace['tokens']) < anchor+k:
                        skipped.append(dict(id=prompt['id'], anchor=anchor, generated=len(trace['tokens'])))
                        continue
                    full = h.rollout(trace, anchor, 'full', 1., k)
                    assert full['native_accepted'] == k, 'branch-cache native replay failure'
                    rates = RATES if split != 'test' else [frozen['rate']]
                    for rate in rates:
                        if args.shards > 1:
                            ordinal = ('train','validation','test').index(split)*10000 + pi*100 + anchor*2 + RATES.index(rate)
                        magnitude = h.lagged_magnitude(trace['activations'][anchor-1], rate)
                        row = dict(id=prompt['id'], dataset=prompt['dataset'], split=split, anchor=anchor,
                                   ordinal=ordinal, cycle_index=pi*len(anchors)+anchors.index(anchor),
                                   rate=rate, prompt_tokens=int(trace['ids'].shape[1]),
                                   target=trace['tokens'][anchor:anchor+k], magnitude=magnitude,
                                   features=trace['features'][anchor-1]+magnitude, full=full)
                        actions = ['base', 0, 1, 2, 3, 4, 5]
                        random.Random(991+ordinal).shuffle(actions)
                        results = {a: h.rollout(trace, anchor, a, rate, k) for a in actions}
                        row['base'], row['rescues'] = results['base'], [results[i] for i in range(6)]
                        stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                        stream.flush()
                        records.append(row)
                        ordinal += 1
                log(f'{split} prompt {pi+1}/{len(data[split])}, windows={len(records)}')
                del trace
        all_rows[split] = records
        if split == 'validation' and args.shards == 1:
            frozen = freeze_policies(all_rows['train'], records)
            dump(args.out/'frozen_policy.json', frozen)
            log(f'frozen retention={frozen["rate"]}, ridge={frozen["ridge"]["regularization"]}')
    dump(args.out/'coverage.json', dict(skipped=skipped, windows={s:len(r) for s,r in all_rows.items()}))
    # Fixed validation subset, never choose representative examples from TEST.
    timing = []
    for di, dataset in enumerate(DATASETS if args.phase != 'trainval' and args.shard_index == 0 else []):
        prompt = next(r for r in data['validation'] if r['dataset'] == dataset)
        trace = h.teacher(h.ids(prompt['prompt']), count)
        anchor = anchors[0]
        if len(trace['tokens']) < anchor+k:
            continue
        actions = ['full', 'base', 0, 1, 2, 3, 4, 5]
        for a in actions:
            h.rollout(trace, anchor, a, frozen['rate'], k)
        for repeat in range(1 if args.smoke else 3):
            order = actions[repeat:] + actions[:repeat]
            for a in order:
                result = h.rollout(trace, anchor, a, frozen['rate'], k)
                timing.append(dict(id=prompt['id'], dataset=dataset, repeat=repeat, **result))
        log(f'timing {dataset} complete')
    dump(args.out/'timing.json', timing)
    dump(args.out/'completion.json', dict(status='complete', elapsed_seconds=time.monotonic()-started,
                                         peak_gpu_memory_gb=torch.cuda.max_memory_allocated()/1e9))
    log('COMPLETE')


if __name__ == '__main__':
    main()
