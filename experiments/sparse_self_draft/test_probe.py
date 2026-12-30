import unittest
import numpy as np
import torch
from transformers import Qwen3Config
from transformers.cache_utils import DynamicCache
from probe import prefix_agreement, committed, branch_cache, fit_ridge, predict, choose_action


class Tests(unittest.TestCase):
    def test_accept_and_correction(self):
        self.assertEqual(prefix_agreement([1, 3, 4], [1, 2, 4]), 1)
        self.assertEqual(committed(0, 4), 1)
        self.assertEqual(committed(3, 4), 4)
        self.assertEqual(committed(4, 4), 4)

    def test_branch_isolation_and_prefix(self):
        cfg = Qwen3Config(num_hidden_layers=2)
        original = DynamicCache(config=cfg)
        for i in range(2):
            original.update(torch.ones(1, 2, 5, 4)*i, torch.ones(1, 2, 5, 4), i)
        child = branch_cache(original, 3, cfg)
        for i in range(2):
            self.assertEqual(child.layers[i].keys.data_ptr(), original.layers[i].keys.data_ptr())
            child.update(torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4), i)
            self.assertEqual(original.layers[i].keys.shape[-2], 5)
            self.assertEqual(child.layers[i].keys.shape[-2], 4)
            self.assertTrue(torch.equal(child.layers[i].keys[..., :3, :], original.layers[i].keys[..., :3, :]))

    def test_ridge_and_policy_no_labels(self):
        x = np.arange(24).reshape(12, 2)
        y = np.column_stack([x[:, 0], -x[:, 0], x[:, 0]*0, x[:, 0]*0, x[:, 0]*0, x[:, 0]*0])
        fitted = fit_ridge(x, y, .1)
        self.assertEqual(int(np.argmax(predict(fitted, x[-1]))), 0)
        row = dict(features=x[-1], magnitude=[0, 1, 2, 3, 4, 5], ordinal=1,
                   rescues=[dict(committed=1, overlap=0)]*6)
        frozen = dict(ridge=fitted, static_action=2)
        before = choose_action(row, 'learned', frozen)
        row['rescues'] = [dict(committed=99, overlap=1)]*6
        self.assertEqual(choose_action(row, 'learned', frozen), before)
        self.assertEqual(choose_action(row, 'magnitude', frozen), 5)

    def test_ratio_oracle_against_exhaustive(self):
        import itertools
        from analyze import measured_cost_oracle
        rows = [dict(rescues=[dict(total_ms=10+i*(a+1), committed=1+(a+i)%4) for a in range(6)]) for i in range(3)]
        expected = min(sum(rows[i]['rescues'][a]['total_ms'] for i,a in enumerate(actions)) /
                       sum(rows[i]['rescues'][a]['committed'] for i,a in enumerate(actions))
                       for actions in itertools.product(range(6),repeat=3))
        self.assertAlmostEqual(measured_cost_oracle(rows)['iteration_ms_per_committed'], expected)

    def test_shard_merge_freezes_before_test(self):
        import json
        from pathlib import Path
        import tempfile
        from probe import dump
        from merge_shards import merge
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = {s:[dict(id=s+str(i)) for i in range(2)] for s in ('train','validation','test')}
            folders = []
            for i in range(2):
                p = root/f's{i}'
                p.mkdir()
                folders.append(p)
                dump(p/'metadata.json',dict(phase='trainval',model='toy',shards=2,shard_index=i,anchors=[4]))
                dump(p/'completion.json',dict(status='complete'))
                dump(p/'dataset.json',data)
                dump(p/'coverage.json',dict(skipped=[]))
                dump(p/'masks.json',{})
                for split in ('train','validation'):
                    records = [dict(id=split+str(i),anchor=4,rate=rate,features=[i,1],
                                    rescues=[dict(committed=1+int(a==i),total_ms=10.) for a in range(6)])
                               for rate in (.5,.75)]
                    (p/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            out = root/'merged'
            merge('trainval',out,folders)
            self.assertTrue((out/'frozen_policy.json').exists())
            self.assertFalse((out/'test.jsonl').exists())
            self.assertFalse((out/'completion.json').exists())
            self.assertEqual(len((out/'train.jsonl').read_text().splitlines()),4)

    def test_uniform_cycle_independent_of_shard_ordinal(self):
        from analyze import set_cycle_indices
        rows = [dict(id=f'test{i}',anchor=a,ordinal=20000+i*100+a*2,rescues=[]) for i in range(2) for a in (4,12,20)]
        set_cycle_indices(rows,dict(test=[dict(id='test0'),dict(id='test1')]),[4,12,20])
        self.assertEqual([choose_action(r,'uniform',{}) for r in rows],list(range(6)))


if __name__ == '__main__':
    unittest.main()
