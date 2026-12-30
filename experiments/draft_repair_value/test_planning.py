"""Checks independent of the model. Run on CPU via unittest."""
import itertools
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import guard
from planning import Arc, build_graph, case, optimum, perfect, scores, shortest


class PlanningChecks(unittest.TestCase):
    def test_vs_exhaustive_subsets(self):
        rng = random.Random(152)
        count = 0
        for n in range(1, 9):
            for _ in range(16):
                prices = {k: rng.randint(1, 13) for k in ['ar', 'cat4', 'cat8']}
                rows = []
                errors = []
                for i in range(n):
                    arcs = [Arc(i, i+1, prices['ar'], 'ar', False, None, 0)]
                    event = (i, 'cat')
                    first = rng.randrange(0, 9)
                    after = rng.randrange(first+1, 10)
                    for a in ['cat4', 'cat8']:
                        k = int(a[-1])
                        base = min(n, i + 1 + min(k, first))
                        changed = min(n, i + 1 + min(k, after))
                        bad = first < k and i + first < n
                        arcs.append(Arc(i, base, prices[a], a, False, event if bad else None, 0))
                        if bad:
                            if event not in errors:
                                errors.append(event)
                            arcs.append(Arc(i, changed, prices[a], a, True, event, 1))
                    rows.append(arcs)
                unlimited = shortest(rows, None)[0][0]
                self.assertLessEqual(perfect(rows), unlimited)
                for b in range(min(3, len(errors))+1):
                    # Enumerate all sets and all paths on each tiny graph, no DP.
                    def search(i, chosen):
                        if i == n:
                            return 0
                        return min(a.cost + search(a.end, chosen) for a in rows[i]
                                   if not a.repair or a.event in chosen)
                    brute = min(search(0, subset) for subset in itertools.combinations(errors, b))
                    value, picked = optimum(rows, b)
                    self.assertEqual(value, brute)
                    self.assertLessEqual(sum(a.repair for a in picked), b)
                    self.assertLessEqual(unlimited, value)
                    if b == 0:
                        self.assertEqual(shortest(rows)[0][0], brute)
                    count += 1
        self.assertGreater(count, 250)

    def test_sharing_and_eos(self):
        rows = []
        for i in range(7):
            raw = {k: dict(L=1, wrong=0, accepted=0) for k in ('4', '8')}
            fixed = {k: dict(L=min(7-i, int(k)+1), accepted=min(7-i, int(k))) for k in ('4', '8')}
            rows.append(dict(i=i, cat=dict(raw=raw, fixed=fixed, margins=[float(i)])))
        tr = dict(id='toy', category='math', edges=rows)
        p = dict(ar=2, cat4=4, cat8=5)
        graph = build_graph(tr, p, tuple(p))
        vals, path = shortest(graph)
        v = scores(tr, graph, vals, path)
        self.assertEqual(len(v), 7)
        self.assertEqual(v[6, 'cat']['delivery'], 0)
        self.assertEqual(v[6, 'cat']['accept'], 1)
        self.assertEqual(v[6, 'cat']['value'], 0)
        out = case(tr, p, 0, tuple(p), random_reps=4)
        self.assertEqual(out['budgets']['primary']['cost_ns']['oracle'], 5_000_000)
        self.assertEqual(out['budgets']['primary']['cost_ns']['delivery'], 5_000_000)
        self.assertEqual(out['budgets']['all']['cost_ns']['value'], out['unrestricted_ns'])

    def test_extra_token_can_have_negative_value(self):
        rows = [[Arc(0, 1, 1, 'cat8', False, (0, 'cat'), 0),
                 Arc(0, 2, 1, 'cat8', True, (0, 'cat'), 1)],
                [Arc(1, 4, 1, 'cat8', False, None, 2)],
                [Arc(2, 3, 1, 'cat8', False, None, 0)],
                [Arc(3, 4, 1, 'cat8', False, None, 0)]]
        v, _ = shortest(rows)
        self.assertEqual(v[1] - v[2], -1)
        self.assertEqual(optimum(rows, 1)[0], 2)

    def test_no_errors(self):
        tr = dict(id='none', category='code', edges=[dict(i=i) for i in range(10)])
        r = case(tr, {'ar': 1.}, 4, ('ar',))
        self.assertEqual({r['baseline_ns']}, set(r['budgets']['primary']['cost_ns'].values()))


class GuardChecks(unittest.TestCase):
    def test_prepare_never_signals_before_a_second_clear_check(self):
        # Occupied -> empty -> reclaimed -> empty twice. CUDA stays blocked
        # until the outer guard explicitly authorizes the selected process.
        empty = [dict(index=0, uuid='unit-test', free=True)]
        busy = [dict(index=0, uuid='unit-test', free=False)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard, 'snapshot',
                side_effect=[busy,empty,busy,empty,empty]), patch.object(guard.time, 'sleep'), \
                patch.object(guard.subprocess, 'Popen') as popen:
            popen.return_value.poll.return_value = None
            card, child = guard.prepare(10, Path(tmp), ['test'], {})
            self.assertEqual(card, empty[0])
            self.assertEqual(popen.call_count, 2)
            child.terminate.assert_called_once()
            child.stdin.write.assert_not_called()

    def test_only_unoccupied(self):
        devices = [[str(i), 'U'+str(i), 'NVIDIA H100', mem, '81559', util, '580'] for
                   i, (mem, util) in enumerate([('12', '0'), ('0', '0'), ('300', '0'), ('5', '100')])]
        with patch.dict(guard.os.environ, {}, clear=True), patch.object(guard, 'smi',
                side_effect=[devices, [['U1', '1000']]]):
            self.assertEqual([r['index'] for r in guard.snapshot() if r['free']], [0])


if __name__ == '__main__':
    unittest.main()
