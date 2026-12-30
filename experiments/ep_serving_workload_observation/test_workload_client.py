import unittest
from workload_client import consume_event, payload, phase_specs


class ClientTest(unittest.TestCase):
    def test_payload(self):
        request = {"prompt": [1, 2], "max_tokens": 9, "ignore_eos": True}
        value = payload(request)
        self.assertEqual(value["prompt"], [1, 2])
        self.assertEqual(value["min_tokens"], 9)
        self.assertTrue(value["return_token_ids"])
        request["ignore_eos"] = False
        self.assertNotIn("min_tokens", payload(request))

    def test_prompt_only_chunk_not_ttft(self):
        row = {"events": [], "ttft_s": None, "last_token_s": None, "num_tokens": 0}
        consume_event({"choices": [{"text": "", "prompt_token_ids": [1, 2]}]}, 0.1, row)
        self.assertIsNone(row["ttft_s"])
        consume_event({"choices": [{"text": "a", "token_ids": [4, 5]}]}, 0.2, row)
        consume_event({"choices": [{"text": "", "finish_reason": "stop"}],
                       "usage": {"completion_tokens": 2}}, 0.3, row)
        self.assertEqual(row["ttft_s"], 0.2)
        self.assertEqual(row["num_tokens"], 2)
        self.assertEqual(len(row["events"]), 1)

    def test_matrix(self):
        self.assertEqual(len(phase_specs()), 6)
        self.assertEqual(len(set(row[0] for row in phase_specs())), 6)


if __name__ == "__main__":
    unittest.main()
