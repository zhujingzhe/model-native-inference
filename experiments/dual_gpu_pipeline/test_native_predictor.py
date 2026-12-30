"""CPU checks for native feature/label alignment and teacher semantics."""

import copy
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm_migration.collect_features import prepare_records
from vllm_migration.train_predictor import norm, teacher_logits, training_rows


class NativePredictorTests(unittest.TestCase):
    def fixture(self):
        record = {"ids": [10, 11, 12, 13], "input_ids": [1, 2]}
        data = {"layer": 18, "feature": torch.arange(3 * 4096).reshape(3, 4096),
                "target": torch.ones(3, 4096), "positions": torch.tensor([2, 3, 4]),
                "input_tokens": torch.tensor([10, 11, 12])}
        return record, data

    def test_labels_predict_next_output_and_exclude_final_unused_proposal(self):
        record, data = self.fixture()
        feature, target, labels = training_rows(record, data, 18)
        self.assertEqual(labels.tolist(), [11, 12])
        self.assertTrue(torch.equal(feature, data["feature"][:2]))
        self.assertEqual(target.shape, (2, 4096))

    def test_shifted_inputs_or_positions_are_rejected(self):
        record, original = self.fixture()
        for key in ("input_tokens", "positions"):
            data = copy.deepcopy(original)
            data[key] += 1
            with self.subTest(field=key), self.assertRaises(ValueError):
                training_rows(record, data, 18)

    def test_teacher_is_already_normalized(self):
        target = torch.tensor([[2.0, 4.0]])
        head = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        actual = teacher_logits(target, head)
        self.assertTrue(torch.equal(actual, F.linear(target, head)))
        self.assertFalse(torch.equal(actual, F.linear(norm(target, torch.ones(2), 1e-6), head)))

    def test_dolly_source_overlap_is_rejected_across_long_variant(self):
        row = {"dataset": "dolly", "source_id": "1", "prompt": "short"}
        manifest = {"train": [row], "validation": [], "test": [],
                    "long_test": [{**row, "dataset": "dolly_long_en", "prompt": "long"}]}
        tokenizer = SimpleNamespace(encode=lambda *a, **k: [1])
        with self.assertRaises(ValueError):
            prepare_records(manifest, tokenizer, 1, 1)


if __name__ == "__main__":
    unittest.main()
