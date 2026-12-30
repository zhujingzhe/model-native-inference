import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
from analyze import aggregate
from probe import conditions, placement


class PlacementTests(unittest.TestCase):
    def test_exact_capacity_and_logical_experts_preserved(self):
        ids = np.tile(np.arange(8), (16, 1))
        for packed in (False, True):
            slots, metrics = placement(ids, packed)
            self.assertEqual([len(s) for s in slots], [64, 64])
            self.assertEqual(sorted(slots[0] + slots[1]), list(range(128)))
            self.assertEqual(sum(m['assignments'] for m in metrics), ids.size)
        self.assertEqual([m['assignments'] for m in placement(ids, True)[1]], [64, 64])

    def test_conditions_use_valid_unique_experts_and_normalized_weights(self):
        cases = conditions()
        self.assertEqual(len(cases), 20)
        for case in cases:
            ids, weights = case['ids'], case['weights']
            self.assertEqual(ids.shape, (case['batch'] * 2, 8))
            self.assertTrue(np.all((ids >= 0) & (ids < 128)))
            self.assertTrue(all(len(set(row)) == 8 for row in ids))
            np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=.002)

    def test_synthetic_controls_match_assignments_but_not_footprint(self):
        cases = {case['name']: case for case in conditions()}
        first = placement(cases['concentrated_b32']['ids'], False)[1]
        second = placement(cases['spread_b32']['ids'], False)[1]
        self.assertEqual([x['assignments'] for x in first], [x['assignments'] for x in second])
        self.assertLess(first[0]['active_experts'], second[0]['active_experts'])

    def test_unmarked_analysis_does_not_invent_stage_times(self):
        with tempfile.TemporaryDirectory() as directory:
            for rank in range(2):
                rows = []
                for case in conditions():
                    for method in ('static', 'count_packed'):
                        _, metrics = placement(case['ids'], method == 'count_packed')
                        elapsed = 2.0 if method == 'static' else 1.0
                        rows.append(dict(case=case['name'], family=case['family'], batch_per_rank=case['batch'],
                            method=method, rank=rank, source_rows=[], routing_ids=case['ids'].tolist(),
                            rank_metrics=metrics, numerical_max_abs_error=0.,
                            repetitions=[dict(wall_ms=elapsed, layer_ms=elapsed,
                                              dispatch_ms=None, expert_ms=None, combine_ms=None) for _ in range(3)]))
                (Path(directory) / f'rank_{rank}.json').write_text(json.dumps(rows))
            result = aggregate(Path(directory))
            self.assertTrue(all(r['layer_speedup_median'] == 2.0 for r in result['real_summary']))
            self.assertTrue(all(r['dispatch_combine_event_fraction_median'] is None for r in result['real_summary']))


if __name__ == '__main__':
    unittest.main()
