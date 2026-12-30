"""Collect every natural prefix and its repair with C04 weights, guarded by guard.py."""
import argparse
import json
import os
import platform
import random
import socket
import sys
import time
from pathlib import Path

from paths import C04, CAP, DATA, MODEL, RESULTS, ROOT, SEED, fingerprint, read, selected, write

sys.path.insert(0, str(C04))
import pilot_common  # sets the original search order for common and recovery_runtime
import recovery_runtime as rr
import torch
import transformers
import triton
import verifier
from student import load_packed
from transitions import anchor, history_check, methods, short_bank, teacher

rr.MODEL = str(MODEL)


def ids_for(row):
    return torch.tensor([row['input_ids']], device='cuda', dtype=torch.long)


def launch(out, rows):
    assert torch.cuda.device_count() == 1
    name = torch.cuda.get_device_name(0)
    assert 'H100' in name
    header = read(out / 'start.json')
    assert header['card']['uuid'] == os.environ['CUDA_VISIBLE_DEVICES']
    paths = [*sorted(MODEL.glob('*.safetensors')), MODEL / 'config.json', MODEL / 'generation_config.json',
             DATA, pilot_common.SOURCE / 'masks/plans.pt',
             *[C04 / 'training' / (d+'_category') / 'packed_w8.pt' for d in ('math', 'code')]]
    inputs = {str(f): dict(bytes=f.stat().st_size, mtime_ns=f.stat().st_mtime_ns) for f in paths}
    env = dict(gpu=name, capability=torch.cuda.get_device_capability(), torch=str(torch.__version__),
               cuda=torch.version.cuda, triton=triton.__version__, transformers=transformers.__version__,
               python=platform.python_version(), seed=SEED, cache=CAP, inputs=inputs, data_sha256=fingerprint(DATA),
               config_sha256=fingerprint(MODEL / 'config.json'), ids=[r['id'] for r in rows],
               protocol_sha256=fingerprint(ROOT / 'PROTOCOL.md'))
    write(out / 'environment.json', dict(env, hostname=socket.gethostname(), gpu_uuid=header['card']['uuid']))
    print('SETUP', name, torch.__version__, 'cache', CAP)
    h, r, _ = rr.setup(max_cache=CAP)
    versions = [(v.data_ptr(), v._version) for v in h.model.parameters()]
    screen = verifier.install(h, r)
    write(out / 'projections.json', screen)
    checks = verifier.check_styles(r, [ids_for(x) for x in rows[:2]], screen['style'])
    write(out / 'checks.json', checks)
    assert checks['selected'], 'Cannot match q1 target on committed prefixes'
    style = checks['selected']
    banks = {}
    for domain in ('math', 'code'):
        path = C04 / 'training' / f'{domain}_category' / 'packed_w8.pt'
        bank = short_bank(domain)
        print('LOAD', bank)
        banks[domain] = load_packed(h, path, bank, expected_domain=domain)
        r.capture(bank, 1)
    assert versions == [(v.data_ptr(), v._version) for v in h.model.parameters()]
    r.select_style(style)
    eos = h.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    assert eos == {151643, 151645}
    write(out / 'models.json', dict(style=style, resident=banks, eos=sorted(eos),
         allocated_bytes=torch.cuda.memory_allocated(), target_versions_unchanged=True))
    print('WARMUP', style)
    for row in rows[:2]:
        ids = ids_for(row)
        for bank, k in methods(row['category']).values():
            rr.natural_generate(r, ids, action=bank, k=k, n=20)
    return r, style, eos


def compatible(out, src):
    a = read(out / 'environment.json')
    b = read(src / 'environment.json')
    # A new card or a new algorithm may supply identical labels. Never reuse
    # timing data from it. Recheck the reference tokens before reusing labels.
    for field in ['hostname', 'gpu_uuid']:
        a.pop(field)
        b.pop(field)
    assert a == b, f'Incompatible software, weights or device at {src}'
    assert read(src / 'models.json')['style'] == read(out / 'models.json')['style']
    def funcs(p):
        return {k: v for k, v in read(p / 'invocation.json')['files'].items()
                if k in ['transitions.py', 'verifier.py', 'paths.py']}
    assert funcs(out) == funcs(src), 'Trace code changed'


def timed(out, r, row, num):
    p = out / f'timing{num:02d}.json'
    ids = ids_for(row)
    options = methods(row['category'])
    attempts, ref = [], None
    for rep in range(3):
        order = list(options)
        random.Random(SEED+1000*rep+num).shuffle(order)
        outputs = {}
        for method in order:
            bank, k = options[method]
            v = rr.natural_generate(r, ids, action=bank, k=k, n=2048)
            outputs[method] = v
        if ref is None:
            ref = outputs['ar']['tokens']
        attempts.append(dict(rep=rep, order=order, outputs=outputs))
        if any(v['tokens'] != ref or not v['eos'] or v['d_tokens'] >= 2038 for v in outputs.values()):
            write(out / f'failure{num:02d}.json', attempts)
            raise RuntimeError('Natural EOS, safety cap or token identity failed')
    result = dict(id=row['id'], category=row['category'], prompt_len=len(row['input_ids']), repeats=attempts)
    write(p, result)
    return ref


def collect(a, r, rows, style, eos, start):
    out = a.out
    sources = [RESULTS / name for name in (a.resume or [])]
    for src in sources:
        compatible(out, src)
    old = {x['id']: x['outputs']['ar']['tokens'] for x in
           map(json.loads, (C04 / 'results/natural/records.jsonl').read_text().splitlines())}
    reuse = {}
    for num, row in enumerate(rows):
        for src in sources:
            file = src / f'q{num:02d}.json'
            if file.exists() and 'source' not in read(file):
                reuse[num] = src
                break
    print('RECOVERABLE', list(reuse))
    # Run remaining questions first to preserve useful work if a card is reclaimed.
    for num in sorted(range(len(rows)), key=lambda n: n in reuse):
        row = rows[num]
        domain = row['category']
        ids = ids_for(row)
        p = ids.shape[1]
        print('TIME', num, row['id'], round(time.monotonic() - start, 1))
        tokens = timed(out, r, row, num)
        filename = f'q{num:02d}.json'
        if num in reuse:
            prior = read(reuse[num] / filename)
            assert prior['id'] == row['id'] and prior['tokens'] == tokens
            write(out / filename, dict(source=reuse[num].name))
            continue
        refs = teacher(r, ids, tokens)
        history = history_check(r, ids, tokens, domain, refs, style)
        r.prefill(ids)
        assert int(r.token) == tokens[0]
        print('GRAPH', num, len(tokens)-1, 'D, same as C04', old[row['id']] == tokens)
        edges = []
        with (out / f'anchors{num:02d}.jsonl').open('x') as raw:
            for i in range(len(tokens)-1):
                edge = anchor(r, domain, p, i, tokens, eos, refs)
                raw.write(json.dumps(edge, separators=(',', ':'), allow_nan=False)+'\n')
                edges.append(edge)
                if i % 50 == 49:
                    raw.flush()
                    print('PREFIX', num, i+1, '/', len(tokens)-1, round(time.monotonic()-start, 1))
        del refs
        write(out / filename, dict(id=row['id'], category=domain, prompt_len=p, tokens=tokens,
                                    same_c04=(old[row['id']] == tokens), history=history, edges=edges))
        print('DONE', num, row['id'], round(time.monotonic()-start, 1))
    write(out / 'complete.json', dict(count=len(rows), sources=[p.name for p in sources],
          peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', nargs='+')
    p.add_argument('--phase', choices=['collect', 'replay'], default='collect')
    a = p.parse_args()
    assert a.out.parent == RESULTS
    start = time.monotonic()
    rows = selected()
    r, style, eos = launch(a.out, rows)
    if a.phase == 'collect':
        collect(a, r, rows, style, eos, start)
    else:
        from rollout import replay
        replay(a, r, rows, eos, start, compatible)


if __name__ == '__main__':
    main()
