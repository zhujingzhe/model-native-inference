"""Match the installed q1 BF16 arithmetic on this GPU. Never import stored Lt choices."""
import statistics
import types

import torch
from lt_ops import Lt, serialize
from projections import bench, project


def per_shape(w, q, lt):
    """Keep native if exact. Otherwise screen local Lt heuristics and row fallbacks."""
    gen = torch.Generator(device='cuda').manual_seed(100201 + q)
    pairs = []
    for _ in range(3):
        x = torch.randn(1, q, w.shape[1], dtype=w.dtype, device=w.device, generator=gen)
        pairs.append((x, project(x, w, 'row')))
    different = [int((project(x, w, 'native') != y).sum()) for x, y in pairs]
    record = dict(native_differences=different)
    if not any(different):
        record['chosen'] = 'native'
        return record, None
    choices = {'row': lambda z: project(z, w, 'row'),
               'stream_rows': lambda z: project(z, w, 'stream_rows')}
    algos = {}
    if lt is not None:
        for search in [q, 1]:
            for algo in lt.heuristics(search, *w.shape, count=32):
                algos[tuple(serialize(algo))] = algo
    trials = {}
    for j, algo in enumerate(algos.values()):
        key = 'local_lt_' + str(j)
        choices[key] = lambda z, a=algo: lt.linear(z.contiguous(), w, a)
    for name, fn in choices.items():
        item = {}
        try:
            item['exact'] = all(torch.equal(fn(x), y) for x, y in pairs)
            if item['exact']:
                item['ms'] = [bench(lambda: fn(pairs[0][0]), rounds=10) for _ in range(3)]
        except RuntimeError as exc:
            item['error'] = str(exc)[:300]
        trials[name] = item
    winner = min((name for name, t in trials.items() if 'ms' in t),
                 key=lambda name: statistics.median(trials[name]['ms']))
    record.update(trials=trials, chosen=winner)
    chosen = None
    if winner.startswith('local_lt'):
        chosen = list(algos.values())[int(winner.split('_')[-1])]
        record['algorithm'] = serialize(chosen)
    return record, chosen


def install(h, runner):
    try:
        lt = Lt()
    except (RuntimeError, OSError, AssertionError) as exc:
        print('local Lt unavailable', repr(exc))
        lt = None
    screen = {}
    methods = {}
    style = 'native'
    for _, module in h.model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        assert module.bias is None
        for q in (5, 9):
            key = (*module.weight.shape, q)
            if key in methods:
                continue
            result, algo = per_shape(module.weight, q, lt)
            screen[','.join(map(str, key))] = result
            name = result['chosen']
            methods[key] = name, algo
            print('BF16', key, name, result['native_differences'])
            if name != 'native':
                style = 'local_exact'
    if style != 'native':
        for _, module in h.model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            original = module.forward

            def forward(self, x, orig=original):
                if h.action == 'full' and h.verify_q > 1 and h.verify_style == 'local_exact':
                    choice, algo = methods[(*self.weight.shape, h.verify_q)]
                    if algo is not None:
                        return lt.linear(x.contiguous(), self.weight, algo)
                    if choice != 'native':
                        return project(x, self.weight, choice)
                return orig(x)
            module.forward = types.MethodType(forward, module)
        runner.capture_style(style)
    runner.select_style(style)
    return dict(style=style, library=lt.library if lt else None, shapes=screen)


def kv(r, pos, n):
    return torch.stack([v[:, :, pos:pos+n, :] for layer in r.cache.layers
                        for v in (layer.keys, layer.values)])


def same_bits(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def target_check(r, ids, style, count=18):
    """Identical supplied inputs, q=1 vs q=5,9. Check both propagated histories."""
    r.select_style(style)
    r.prefill(ids)
    pos = ids.shape[1]
    refs, tokens = [], [r.token.clone()]
    for _ in range(count):
        r.replay('full', 1)
        refs.append(r.logits['full', 1].clone())
        tokens.append(r.token.clone())
    seq = torch.cat(tokens, dim=1)
    logits = torch.cat(refs, dim=1)
    ref = kv(r, pos, count)
    rows = []
    for q in (5, 9):
        r.prefill(ids)
        assert int(r.token) == int(seq[0, 0])
        for offset in range(0, count-q+1, q):
            block, actual = r.verify(seq[:, offset:offset+q], pos + offset, style=style)
            rows.append(dict(q=q, offset=offset,
                             tokens=torch.equal(block, seq[:, offset+1:offset+q+1]),
                             logits=same_bits(actual, logits[:, offset:offset+q]),
                             kv=same_bits(kv(r, pos+offset, q), ref[:, :, :, offset:offset+q, :])))
    return rows


def check_styles(r, id_list, primary):
    result = {}
    for style in dict.fromkeys([primary, 'row_linears']):
        if style == 'row_linears' and (style, 5) not in r.verify_graphs:
            r.capture_style(style)
        checks = [target_check(r, ids, style) for ids in id_list]
        result[style] = checks
        good = all(x['tokens'] and x['logits'] and x['kv'] for group in checks for x in group)
        print('check q1 vs q5/q9', style, good)
        if good:
            r.select_style(style)
            return dict(checks=result, selected=style)
    return dict(checks=result, selected=None)
