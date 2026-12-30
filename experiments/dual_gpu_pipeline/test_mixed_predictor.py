"""Small CPU checks for loss direction, paired ablations and split boundaries."""

import json
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from mixed_predictor import distillation_loss, selected_records
from prepare_mixed_predictor import normalized


class MixedPredictorTests(unittest.TestCase):
    def test_full_kl_direction_and_ce(self):
        student = torch.tensor([[2.0, 0.0, -1.0]], requires_grad=True)
        teacher = torch.tensor([[0.0, 2.0, -1.0]])
        labels = torch.tensor([1])
        loss, ce, kl = distillation_loss(student, labels, teacher)
        p, logq = teacher.softmax(-1), student.log_softmax(-1)
        expected_kl = (p * (p.log() - logq)).sum()
        torch.testing.assert_close(kl, expected_kl)
        torch.testing.assert_close(loss, 0.5 * F.cross_entropy(student, labels) + 0.5 * expected_kl)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        pure, _, zero = distillation_loss(student.detach(), labels)
        torch.testing.assert_close(pure, ce)
        self.assertEqual(zero.item(), 0)

    def test_shards_partition_records(self):
        records = [{"source_id": str(i), "length_group": "short" if i % 3 else "long"} for i in range(17)]
        parts = [r for group in ("short", "long") for shard in (0, 1)
                 for r in selected_records({"train": records}, "train", group, shard)]
        self.assertEqual(sorted(r["source_id"] for r in records), sorted(r["source_id"] for r in parts))

    def test_frozen_manifest_has_fresh_tests(self):
        root = Path(__file__).parent / "results"
        path = root / "mixed_predictor_20260923/data/manifest.json"
        if not path.exists():
            self.skipTest("experiment manifest not generated")
        current = json.loads(path.read_text())
        old = json.loads((root / "multidata_predictor_20260923/data/manifest.json").read_text())
        old_prompts = {normalized(r["prompt"]) for s in ("train", "validation", "test", "long_test") for r in old[s]}
        new_tests = {normalized(r["prompt"]) for s in ("test", "long_test") for r in current[s]}
        self.assertFalse(old_prompts & new_tests)
        splits = [{normalized(r["prompt"]) for r in current[s]} for s in ("train", "validation", "test", "long_test")]
        for i, left in enumerate(splits):
            for right in splits[i + 1:]:
                self.assertFalse(left & right)
        self.assertEqual(len(current["train"]), 1856)
        self.assertEqual(len(current["validation"]), 320)
        self.assertEqual(len(current["test"]) + len(current["long_test"]), 344)

    def test_recollected_old_training_trajectories_are_unchanged(self):
        root = Path(__file__).parent / "results"
        previous = root / "multidata_predictor_20260923/run/train_states.json"
        current = root / "mixed_predictor_20260923/run"
        paths = [current / f"train_short_{shard}.json" for shard in (0, 1)]
        if not previous.exists() or not all(p.exists() for p in paths):
            self.skipTest("collection not yet complete")
        reference = {(r["dataset"], r["source_id"]): r["ids"] for r in json.loads(previous.read_text())["records"]}
        checked = 0
        for path in paths:
            for row in json.loads(path.read_text())["records"]:
                key = row["dataset"], row["source_id"]
                if key in reference:
                    self.assertEqual(row["ids"], reference[key])
                    checked += 1
        self.assertEqual(checked, 576)


if __name__ == "__main__":
    unittest.main()
