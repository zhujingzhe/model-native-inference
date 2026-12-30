"""CPU-only checks for paired prompt-level benchmark aggregation."""

import unittest

import torch

from benchmark_multidata_predictor import summarize
from multidata_predictor import evaluate


class MetricsTest(unittest.TestCase):
    def test_pairing_macro_and_bootstrap(self):
        records = []
        for dataset in ("math", "code"):
            for prompt in range(3):
                for rnd in range(2):
                    for name, seconds in (("single_graph", 2.0), ("trained", 1.0)):
                        records.append({"dataset": dataset, "prompt_key": f"{dataset}:{prompt}",
                                        "round": rnd, "name": name, "seconds": seconds,
                                        "tokens": 10, "stats": {"attempts": 8, "hits": 4}, "exact_match": True})
        summary = summarize(records, bootstraps=100)
        row = summary["overall"]["trained"]
        self.assertEqual(row["speedup"], 2.0)
        self.assertEqual(row["dataset_macro_speedup"], 2.0)
        self.assertEqual(row["prompt_bootstrap_95ci"], [2.0, 2.0])
        self.assertEqual(row["unique_prompts"], 6)
        self.assertEqual(row["hit_rate"], 0.5)
        self.assertEqual(row["coverage"], 1.0)
        self.assertEqual(summary["datasets"]["math"]["trained"]["unique_prompts"], 3)

    def test_mismatched_prompts_fail(self):
        records = [{"dataset": "math", "prompt_key": f"math:{idx}", "name": name,
                    "seconds": 1.0, "tokens": 5, "stats": {}, "exact_match": True}
                   for idx, name in enumerate(("single_graph", "trained"))]
        with self.assertRaises(ValueError):
            summarize(records)

    def test_prediction_metrics_keep_dataset_and_prompt_boundaries(self):
        hidden = torch.tensor([[3, 0, 0], [0, 3, 0], [0, 0, 3]], dtype=torch.bfloat16)
        labels = torch.tensor([0, 0, 2])
        data = {"prompt_ids": torch.tensor([0, 0, 1]),
                "records": [{"dataset": "math", "source_id": "m"},
                            {"dataset": "code", "source_id": "c"}]}
        metrics = evaluate(torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity(),
                           hidden, labels, data, batch_size=2)
        self.assertEqual(metrics["datasets"]["math"]["accuracy"], 0.5)
        self.assertEqual(metrics["datasets"]["code"]["accuracy"], 1.0)
        self.assertEqual(metrics["macro_accuracy"], 0.75)
        self.assertEqual(metrics["per_prompt"][0]["positions"], 2)
        self.assertEqual(metrics["per_prompt"][0]["gates"][0]["attempts"], 2)


if __name__ == "__main__":
    unittest.main()
