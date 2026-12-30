"""Independent readback of allocated budgets, routes, raw traces and releases."""
import argparse
from collections import Counter
import json
import time

from cpu_analysis import reconstruct
from paths import RESULTS, ROOT, read, selected, traces, write, fingerprint
from planning import BUDGETS, FRACTION, SIMPLE


def replay_plan(route, trace, prices, counts, selected_events=None, cap=None):
    """Use only the raw round files here. Do not call the graph optimizer."""
    expected = 0
    cost = 0
    used = []
    for src, action, repaired, end in route:
        assert src == expected
        if action == 'ar':
            assert not repaired
            length = 1
        else:
            f, k = action[:-1], action[-1]
            item = trace['edges'][src][f]
            length = item['fixed' if repaired else 'raw'][k]['L']
            if repaired:
                assert item['raw'][k]['wrong'] is not None
                if selected_events is not None:
                    assert [src,f] in selected_events
                used.append((src,f))
        expected += length
        assert end == expected
        cost += round(1e6 * prices[action])
    assert expected == len(trace['tokens'])-1
    assert len(used) == len(set(used)) and (cap is None or len(used) <= cap)
    counts['paths'] += 1
    counts['arcs'] += len(route)
    return cost


def compare_cpu(t, cpu):
    same = 0
    for x, y in zip(t['tokens'], cpu['tokens']):
        if x != y:
            break
        same += 1
    # Only use matching teacher tokens up to and including a possible bonus.
    stats = Counter()
    for i, e in enumerate(t['edges']):
        for action in ('full8','cat4','cat8'):
            family, k = action[:-1],action[-1]
            if same < min(i+int(k)+2, len(t['tokens'])):
                continue
            d, q = e[family], cpu['edges'][i][family]
            stats['paired'] += 1
            stats['same_L'] += int(d['raw'][k]['L'] == q['raw'][k]['L'])
            j = d['raw'][k]['wrong']
            if j is not None:
                stats['gpu_bad'] += 1
                if q['raw'][k]['wrong'] == j:
                    stats['matched_bad'] += 1
                    stats['matched_Lprime'] += int(d['fixed'][k]['L'] == q['fixed'][k]['L'])
    return same, stats


def check_guard(out):
    status = read(out/'end.json')
    release = read(out/'release.json')
    assert release['child_exited'] and release['no_worker_context']
    assert status['observed_on_gpu'] and status['exit_code'] == 0 and 'stop' not in status
    uuid = status['card']['uuid']
    samples = list(map(json.loads,(out / 'availability.jsonl').read_text().splitlines()))[-2:]
    samples.append(read(out/'before_cuda.json'))
    for row in samples:
        card, = [c for c in row['cards'] if c['uuid'] == uuid]
        assert card['free'] and card['used'] <= 256 and not card['contexts'] and card['util'] <= 3
    assert read(out/'environment.json')['gpu_uuid'] == uuid
    return [r['time'] for r in samples]


def verify(src, cpu, playback):
    start = time.monotonic()
    samples = {src.name: check_guard(src)}
    if playback:
        samples[playback.name] = check_guard(playback)
        from check_replay import review
        assert review(playback) == read(playback / 'analysis.json')
    rows = selected()
    data = traces(src, rows)
    history = {r['id']: r for r in read(cpu / 'windows.json')}
    folder = src / 'analysis'
    summary = read(folder / 'summary.json')
    prices = summary['prices_ms']
    counts = Counter()
    comparisons = []
    cpu_counts = Counter()
    for i,(t,c) in enumerate(zip(data,read(folder / 'cases.json'),strict=True)):
        assert t['id'] == c['id'] and c['n'] == len(t['tokens'])-1
        raw_src = RESULTS / read(src / f'q{i:02d}.json').get('source',src.name)
        rows = list(map(json.loads, (raw_src / f'anchors{i:02d}.jsonl').read_text().splitlines()))
        assert rows == t['edges']
        counts['anchors_in_both_files'] += len(rows)
        assert replay_plan(c['baseline'], t, prices, counts, cap=0) == c['baseline_ns']
        assert replay_plan(c['unrestricted'], t, prices, counts) == c['unrestricted_ns']
        for tag in BUDGETS:
            item = c['budgets'][str(tag)]
            B = item['B']
            if tag == FRACTION:
                assert B == (c['n']+89)//90
            for method, path in item['paths'].items():
                picks = item['selected'].get(method)
                if picks is not None:
                    assert len(set(tuple(x) for x in picks)) == len(picks)
                    assert B is None or len(picks) <= B
                assert sum(x[2] for x in path) == item['used'][method]
                assert replay_plan(path,t,prices,counts,picks,B) == item['cost_ns'][method]
            assert item['cost_ns']['oracle'] == min(item['cost_ns'].values())
        old = history[t['id']]
        same, stats = compare_cpu(t, reconstruct(old))
        assert (old['tokens']==t['tokens']) == t['same_c04']
        cpu_counts.update(stats)
        comparisons.append(dict(id=t['id'], common_output_prefix=same, same=t['same_c04'],
                                original_D=len(old['tokens'])-1, current_D=c['n'], **stats))
    assert len(comparisons) == 16
    sessions = {}
    for p in sorted(RESULTS.glob('run_*/start.json')):
        x = read(p.with_name('end.json'))
        assert read(p.with_name('release.json'))['no_worker_context']
        sessions[p.parent.name] = dict(seconds=x['seconds'], exit_code=x['exit_code'],
             device=x['card']['index'], seen=x['observed_on_gpu'], stop=x.get('stop'))
    seconds = sum(x['seconds'] for x in sessions.values())
    assert seconds <= 3600
    for file in ['transitions.py','gpu.py','verifier.py','paths.py','PROTOCOL.md']:
        assert read(src / 'invocation.json')['files'][file] == fingerprint(ROOT / file)
    return dict(checked=True, counts=counts, same_output_history=sum(t['same'] for t in comparisons),
                comparisons=comparisons, common_prefix_cpu_windows=cpu_counts, samples=samples,
                sessions=sessions, total_guarded_seconds=seconds, hours=seconds/3600,
                wall_s=time.monotonic()-start, timestamp=time.time())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--cpu', default='run_004')
    p.add_argument('--replay')
    p.add_argument('--file',default='readback.json')
    args = p.parse_args()
    src = RESULTS / args.run
    result = verify(src,RESULTS / args.cpu,RESULTS / args.replay if args.replay else None)
    write(src / 'analysis'/args.file,result)
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},indent=2))
