"""CPU checks for the layer/checkpoint experiment's predeclared boundaries."""

import json
from pathlib import Path
import unittest

import torch

from benchmark_layer_checkpoint_search import macro_scores, name_for, spec_for
from layer_checkpoint_search import LAYERS, checkpoint_candidates, layer_view
from prepare_mixed_predictor import normalized


class LayerSearchTests(unittest.TestCase):
    def test_checkpoint_grid_includes_control_and_valid_stops(self):
        total = 0
        for layer in LAYERS:
            checkpoints = checkpoint_candidates(layer)
            self.assertIn(0, checkpoints)
            self.assertEqual(checkpoints, sorted(set(checkpoints)))
            self.assertTrue(all(0 <= c < layer for c in checkpoints))
            total += len(checkpoints)
            for checkpoint in checkpoints:
                self.assertEqual(spec_for(name_for(layer, checkpoint)), {"layer": layer, "checkpoint": checkpoint})
        self.assertEqual(total, 43)

    def test_layer_feature_alignment(self):
        data = {"hidden": torch.arange(2 * 8 * 3).view(2, 8, 3), "labels": torch.tensor([0, 1])}
        for index, layer in enumerate(LAYERS):
            view = layer_view(data, layer)
            torch.testing.assert_close(view["hidden"][:, 0], data["hidden"][:, index])
            self.assertIs(view["labels"], data["labels"])

    def test_validation_selection_is_dataset_macro(self):
        blocks = [{"summary": {"datasets": {"a": {"single_graph": {"speedup": 1}, "L17_C0": {"speedup": 1.2}},
                                                "b": {"single_graph": {"speedup": 1}, "L17_C0": {"speedup": 1.4}}}}},
                  {"summary": {"datasets": {"c": {"single_graph": {"speedup": 1}, "L17_C0": {"speedup": 1.0}}}}}]
        self.assertAlmostEqual(macro_scores(blocks)["L17_C0"], 1.2)

    def test_fresh_holdout_and_unchanged_training(self):
        root = Path(__file__).parent / "results"
        current_path = root / "layer_checkpoint_search_20260923/manifest.json"
        if not current_path.exists():
            self.skipTest("manifest not prepared")
        current = json.loads(current_path.read_text())
        previous = json.loads((root / "mixed_predictor_20260923/data/manifest.json").read_text())
        original = json.loads((root / "multidata_predictor_20260923/data/manifest.json").read_text())
        for split in ("train", "validation"):
            self.assertEqual(current[split], previous[split])
        old_prompts = {normalized(r["prompt"]) for prior in (previous, original)
                       for split in ("train", "validation", "test", "long_test") for r in prior[split]}
        fresh = [normalized(r["prompt"]) for split in ("test", "long_test") for r in current[split]]
        self.assertEqual(len(fresh), len(set(fresh)))
        self.assertFalse(set(fresh) & old_prompts)
        self.assertEqual(len(fresh), 336)
        self.assertNotIn("multifieldqa_en", {r["dataset"] for r in current["long_test"]})
        self.assertEqual(current["excluded_test_datasets"]["multifieldqa_en"]["fresh_document_groups"], 1)


if __name__ == "__main__":
    unittest.main()
