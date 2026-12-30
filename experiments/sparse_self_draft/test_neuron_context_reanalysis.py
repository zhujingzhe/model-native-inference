import copy
import unittest

import numpy as np

from neuron_context_reanalysis import choose, fit_fixed_policies, opportunities


def row(domain, commits, split='train'):
    return dict(dataset=domain, split=split, features=[1., 2.], magnitude=[0, 1, 4, 3, 2, 1],
                rescues=[dict(committed=c, overlap=0.) for c in commits])


class ContextTests(unittest.TestCase):
    def test_train_only_and_deterministic_ties(self):
        rows = [row('a', [2, 2, 1, 1, 1, 1]), row('b', [1, 3, 1, 1, 1, 1])]
        fitted = fit_fixed_policies(rows)
        self.assertEqual(fitted, dict(global_action=1, domain_actions=dict(a=0, b=1)))
        with self.assertRaises(AssertionError):
            fit_fixed_policies([row('a', [1]*6, 'test')])

    def test_deployable_choices_do_not_read_test_outcomes(self):
        fitted = dict(global_action=1, domain_actions=dict(a=4))
        weights = np.zeros((3, 6))
        weights[0, 3] = 1.
        frozen = dict(ridge=dict(mean=[0., 0.], scale=[1., 1.], weights=weights.tolist()))
        sample = row('a', [1, 2, 3, 4, 2, 1], 'test')
        changed = copy.deepcopy(sample)
        del changed['rescues']
        for name, expected in [('fixed', 1), ('domain_fixed', 4), ('lagged_magnitude', 2), ('frozen_ridge', 3)]:
            self.assertEqual(choose(sample, name, fitted, frozen), expected)
            self.assertEqual(choose(changed, name, fitted, frozen), expected)
        changed['dataset'] = 'unseen'
        self.assertEqual(choose(changed, 'domain_fixed', fitted, frozen), 1)

    def test_oracle_explicitly_uses_outcomes_and_overlap_tiebreak(self):
        sample = row('a', [1, 3, 3, 2, 1, 1], 'test')
        self.assertEqual(choose(sample, 'test_oracle', {}, {}), 1)
        sample['rescues'][2]['overlap'] = .9
        self.assertEqual(choose(sample, 'test_oracle', {}, {}), 2)

    def test_tied_groups_are_not_false_context_variation(self):
        rows = [row('a', [4]*6), row('a', [2, 4, 1, 1, 1, 1]), row('b', [3, 3, 1, 1, 1, 1])]
        value = opportunities(rows, 0)
        self.assertEqual(value['fixed_is_tied_best_windows'], 2)
        self.assertEqual(value['strict_improvement_possible_windows'], 1)
        self.assertEqual(value['all_six_groups_equal_windows'], 1)
        self.assertEqual(value['unique_best_group_windows'], 1)
        self.assertEqual(value['oracle_extra_committed_total'], 2)
        self.assertEqual(value['best_membership_counts']['1'], 3)


if __name__ == '__main__':
    unittest.main()
