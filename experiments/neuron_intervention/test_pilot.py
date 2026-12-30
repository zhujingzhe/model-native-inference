"""CPU protocol tests, using unittest so no new dependencies are needed."""
import unittest
import numpy as np
from pilot import make_data, trajectory_category, cluster_groups, ridge_fit, ridge_predict, stats, gate_active


class PilotTests(unittest.TestCase):
    def test_data_reproducible_disjoint_and_truth(self):
        counts = dict(discovery=24, calibration=24, validation=24, test=24)
        data = make_data(counts)
        self.assertEqual(data, make_data(counts))
        sigs = [r['program_signature'] for rows in data.values() for r in rows]
        self.assertEqual(len(sigs), len(set(sigs)))
        import json
        for rows in data.values():
            for r in rows:
                item = json.loads(r['program_signature'])
                if item[0] == 0:
                    _, initial, ops, target = item
                    state = dict(zip('abc', initial))
                    for op in ops:
                        if op[0] == 'swap':
                            state[op[1]], state[op[2]] = state[op[2]], state[op[1]]
                        else:
                            _, dst, src, mul, bias = op
                            state[dst] = (state[dst] + mul*state[src] + bias) % 10
                    self.assertEqual(r['answer'], state[target])
                else:
                    _, initial, ops = item
                    value = initial
                    for op, term in ops:
                        value = value + term if op == '+' else value - term if op == '-' else value * term
                    self.assertEqual(r['answer'], value % 10)

    def test_categories(self):
        self.assertEqual(trajectory_category([1, 1], 1), 'always_correct')
        self.assertEqual(trajectory_category([2, 3], 1), 'always_wrong')
        self.assertEqual(trajectory_category([2, 1], 1), 'eventually_correct')
        self.assertEqual(trajectory_category([1, 2, 1, 3], 1), 'correct_then_wrong')

    def test_groups(self):
        x = np.random.default_rng(2).normal(size=(24, 160))
        a, b = cluster_groups(x, 16, 1), cluster_groups(x, 16, 1)
        self.assertEqual(a, b)
        self.assertTrue(all(len(g) == len(set(g)) == 16 for g in a))

    def test_gate_and_statistics(self):
        x = np.arange(30).reshape(10, 3)
        fit = ridge_fit(x, np.arange(10))
        self.assertEqual(ridge_predict(fit, x).shape, (10,))
        self.assertFalse(gate_active(fit, x[0], 'never'))
        self.assertTrue(gate_active(fit, x[0], 'always'))
        rows = [dict(baseline=dict(correct=a, token_id=a), new=dict(correct=b, token_id=b))
                for a, b in [(False, True), (True, False), (True, True), (False, True)]]
        s = stats(rows, 'new')
        self.assertEqual((s['repaired'], s['broken'], s['net']), (2, 1, 1))
        self.assertEqual(s['delta_pp'], 25.0)


if __name__ == '__main__':
    unittest.main()
