"""CPU-only tests: data semantics, privacy, and frozen selection behavior."""
import unittest

from prepare_workloads import select_request, template_token_count


def sample(turns=4):
    conversation = []
    for i in range(turns):
        common = {"turn_identifier": i + 10, "hashed_ip": "do_not_save", "header": {"secret": "x"}}
        conversation += [dict(common, role="user", content=f"user-{i}", timestamp=None, language="English"),
                         dict(common, role="assistant", content=f"assistant-{i}", timestamp=f"2023-01-01T00:00:0{i}Z")]
    return {"row_idx": 1, "truncated_cells": [], "row": {"conversation_hash": "hash", "turn": turns,
            "conversation": conversation, "toxic": False, "timestamp": "final", "language": "English"}}


class PrepareTests(unittest.TestCase):
    def test_chat_template_requests_flat_ids_not_batchencoding(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.kwargs = kwargs
                return [5, 6, 7] if kwargs.get("return_dict") is False else {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1]}
        tokenizer = Tokenizer()
        self.assertEqual(template_token_count(tokenizer, [{"role": "user", "content": "hello"}]), 3)
        self.assertIs(tokenizer.kwargs["enable_thinking"], False)

    def test_first_three_rule_preserves_exact_history(self):
        request, ledger = select_request(sample(), "rev", lambda _: 10)
        self.assertEqual(request["messages"][-1]["content"], "user-2")
        self.assertEqual(len(request["messages"]), 5)
        self.assertEqual(request["source_assistant_completion_timestamp"], "2023-01-01T00:00:02Z")
        self.assertEqual(ledger["selected_user_ordinal"], 3)

    def test_no_timestamp_fabrication_and_demographics_dropped(self):
        request, _ = select_request(sample(), "rev", lambda _: 10)
        self.assertIsNone(request["arrival_timestamp"])
        self.assertIsNone(request["source_user_timestamp"])
        self.assertNotIn("hashed_ip", repr(request))
        self.assertNotIn("header", repr(request))
        self.assertNotIn("do_not_save", repr(request))

    def test_drop_long_without_fallback(self):
        request, ledger = select_request(sample(), "rev", lambda _: 16385)
        self.assertIsNone(request)
        self.assertEqual(ledger["reason"], "prompt_exceeds_token_limit_no_truncation")
        self.assertEqual(ledger["selected_user_ordinal"], 3)

    def test_truncated_and_empty_history_rejected(self):
        entry = sample()
        entry["truncated_cells"] = ["conversation"]
        self.assertIsNone(select_request(entry, "rev", lambda _: 10)[0])
        entry = sample()
        entry["row"]["conversation"][0]["content"] = " "
        self.assertIsNone(select_request(entry, "rev", lambda _: 10)[0])

    def test_single_turn_and_duplicate_retained(self):
        request, _ = select_request(sample(1), "rev", lambda _: 10)
        self.assertEqual(len(request["messages"]), 1)
        self.assertEqual(request, select_request(sample(1), "rev", lambda _: 10)[0])


if __name__ == "__main__":
    unittest.main()
