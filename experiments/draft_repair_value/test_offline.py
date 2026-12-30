"""Exercise the offline pipeline on a synthetic finite alphabet, without writing fake runs."""
import contextlib
import io
import itertools
import random
from pathlib import Path
import tempfile
import unittest

from analyze import analyze
from audit import commit
from cpu_analysis import reconstruct, scores as forced_scores
from paths import read, selected, write
from planning import CORE
from robustness import checks, pool


def fake_family(remaining, rng, category):
    truth = (remaining+[0]*9)[:9]
    wrong = rng.randrange(10) if category else rng.randrange(17)
    original = truth[:8]
    if wrong < 8:
        original[wrong] += 99
    row = dict(draft=original, margins=[rng.random() for _ in range(8)], raw={})
    for stage in ['raw', 'fixed']:
        if stage == 'fixed':
            if row['raw']['8']['wrong'] is None:
                break
            row['repair'] = truth[:8]
            row['fixed'] = {}
            next_bad = rng.randrange(wrong+1, 10)
            if next_bad < 8:
                row['repair'][next_bad] += 15
        for k in ([8, 4] if category else [8]):
            if stage == 'fixed' and wrong >= k:
                continue
            proposed = row['draft' if stage == 'raw' else 'repair']
            ts, ac, j = commit(proposed[:k], truth[:k+1])
            row[stage][str(k)] = dict(L=len(ts), accepted=ac, wrong=j, verified=truth[:k+1])
    return row


def make_example(root, row, num):
    rng = random.Random(num)
    n = rng.randint(11, 45)
    tokens = [16]*n+[151645]
    edges = [dict(i=i, cat=fake_family(tokens[i+1:], rng, True), full=fake_family(tokens[i+1:], rng, False))
             for i in range(n)]
    hist = [dict(history_q=q, prefix_D=9, fresh=[], fixed=[], verified=[], equal_prefix_kv=True,
                 equal_fixed_logits_kv=True, equal_fresh=True) for q in (1,5,9)]
    trace = dict(id=row['id'], category=row['category'], tokens=tokens, edges=edges, same_c04=False, history=hist)
    write(root / f'q{num:02d}.json', trace)
    prices = dict(ar=5, cat8=29, cat4=16, full8=32)
    outputs = {}
    for m in CORE:
        i = 0
        count = 0
        while i < n:
            i += 1 if m == 'ar' else edges[i][m[:-1]]['raw'][m[-1]]['L']
            count += 1
        outputs[m] = dict(tokens=tokens, eos=True, truncated=False, d_tokens=n,
                          rounds=count, prefill_ms=10, decode_ms=prices[m]*count)
    write(root / f'timing{num:02d}.json', dict(id=row['id'],
          repeats=[dict(rep=rep, order=list(CORE), outputs=outputs) for rep in range(3)]))


class OfflineChecks(unittest.TestCase):
    def test_cpu_window_includes_bonus(self):
        family = dict(predictions=[[4]*8 for _ in range(12)], margins=[[1.]*8 for _ in range(12)])
        sample = reconstruct(dict(tokens=[4]*12+[151645], id='toy', category='code', full=family, cat=family))
        for i, edge in enumerate(sample['edges']):
            self.assertEqual(edge['full']['raw']['8']['L'], min(9,12-i))
            self.assertEqual(edge['cat']['raw']['4']['L'], min(5,12-i))
        family['predictions'][0][6] = 7
        repaired = reconstruct(dict(tokens=[4]*12+[151645], id='toy', category='code', full=family,cat=family))
        self.assertEqual(repaired['edges'][0]['full']['fixed']['8']['L'], 9)

    def test_two_error_identity(self):
        # A free-running proposal can change arbitrarily after its first wrong token.
        rng = random.Random(923)
        eos = 151645
        for n in range(1,10):
            for k in [4,8]:
                for _ in range(60):
                    truth = [rng.randrange(25) for _ in range(n-1)] + [eos]
                    target = truth+[77]*(9-n)
                    forced = [t if rng.random() < .7 else t+1 for t in target[:8]]
                    expected = forced_scores(forced, truth, k)
                    for rep, score in enumerate(expected):
                        if score is None:
                            continue
                        proposed = []
                        verified = []
                        for j in range(k):
                            canonical = proposed == target[:j]
                            verified.append(target[j] if canonical else 97)
                            draft = forced[j] if canonical else 98
                            if rep and expected[0]['wrong'] == j:
                                draft = target[j]
                            proposed.append(draft)
                        verified.append(target[k] if proposed == target[:k] else 97)
                        new, acc, bad = commit(proposed, verified)
                        self.assertEqual((len(new), acc, bad), (score['L'],score['accepted'],score['wrong']))
                        self.assertEqual(new,truth[:len(new)])

    def test_workflow(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root / 'complete.json', dict(count=16))
            write(root / 'release.json', dict(no_worker_context=True))
            for i, row in enumerate(selected()):
                make_example(root, row, i)
            with contextlib.redirect_stdout(io.StringIO()):
                analyze(root, root / 'analysis')
            s = read(root / 'analysis/summary.json')
            a = checks(root)
            self.assertGreaterEqual(a['deduplicate']['events'], a['deduplicate']['targets'])
            self.assertGreaterEqual(a['pooled']['oracle_vs_original_simple']+1e-12,
                                    s['main']['budgets']['primary']['oracle_vs_simple'])

    def test_global_budget_exhaustive(self):
        curves = [[95, 91, 81, 60], [100, 99, 98, 4], [19, 5]]
        cost, assigned = pool(curves, 7)
        for b in range(8):
            brute = min(sum(curve[k] for curve, k in zip(curves, solution)) for solution in
                        itertools.product(*(range(len(curve)) for curve in curves)) if sum(solution) <= b)
            self.assertEqual(cost[b], brute)
        self.assertLessEqual(sum(assigned), 7)


if __name__ == '__main__':
    unittest.main()
