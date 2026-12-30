import unittest
from prepare_trace import BLOCK_SIZE, block_tokens, inflate, reject_reason


class PrepareTraceTests(unittest.TestCase):
    def row(self, length=32, output=20, hashes=None, timestamp=10.0):
        return {"timestamp": timestamp, "input_length": length, "output_length": output,
                "hash_ids": hashes if hashes is not None else [1, 2]}

    def test_determinism_and_seed(self):
        vocab = list(range(1000))
        self.assertEqual(block_tokens(12, 1234, vocab), block_tokens(12, 1234, vocab))
        self.assertNotEqual(block_tokens(12, 1234, vocab), block_tokens(12, 1235, vocab))
        self.assertEqual(len(block_tokens(12, 1234, vocab)), BLOCK_SIZE)

    def test_exact_shape_and_shared_prefix(self):
        a = self.row(hashes=[1, 2])
        b = self.row(length=37, hashes=[1, 2, 3], timestamp=11.25)
        outputs, rejects, _ = inflate([a, b], list(range(1000)))
        self.assertFalse(rejects)
        self.assertEqual(len(outputs[0]["prompt_token_ids"]), 32)
        self.assertEqual(len(outputs[1]["prompt_token_ids"]), 37)
        self.assertEqual(outputs[0]["prompt_token_ids"], outputs[1]["prompt_token_ids"][:32])
        self.assertEqual(outputs[1]["arrival_s"], 1.25)

    def test_no_truncation_and_source_origin(self):
        rows = [self.row(output=2049, timestamp=10), self.row(timestamp=12)]
        outputs, rejects, _ = inflate(rows, list(range(1000)))
        self.assertEqual(len(rejects), 1)
        self.assertEqual(outputs[0]["arrival_s"], 2)
        self.assertEqual(outputs[0]["source_line"], 2)
        self.assertEqual(outputs[0]["target_output_tokens"], 20)

    def test_limits_hash_validation(self):
        self.assertEqual(reject_reason(self.row(length=32768)), "context_exceeds_limit_no_truncation")
        self.assertEqual(reject_reason(self.row(length=33)), "hash_count_not_ceil_input_div16")
        self.assertEqual(reject_reason(self.row(output=0)), "nonpositive_or_noninteger_length")
        self.assertIsNone(reject_reason(self.row(length=31)))

    def test_ragged_tail_same_hash_stays_prefix(self):
        rows = [self.row(length=19, hashes=[4, 5]), self.row(length=23, hashes=[4, 5])]
        outputs, _, _ = inflate(rows, list(range(1000)))
        self.assertEqual(outputs[0]["prompt_token_ids"], outputs[1]["prompt_token_ids"][:19])


if __name__ == "__main__":
    unittest.main()
