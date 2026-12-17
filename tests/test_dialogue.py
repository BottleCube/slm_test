import unittest
from types import SimpleNamespace

import torch

from dialogue import IGNORE, ROLE_PIECES, ChatTokenizer, encode_conversation, reply
from slm import BOS


class RecordingModel:
    def __init__(self, ctx, vocab_size, next_ids):
        self.c = SimpleNamespace(ctx=ctx)
        self.vocab_size = vocab_size
        self.next_ids = iter(next_ids)
        self.inputs = []

    def __call__(self, ids):
        self.inputs.append(ids[0].tolist())
        logits = torch.zeros(1, ids.size(1), self.vocab_size)
        logits[0, -1, next(self.next_ids)] = 1
        return logits


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ChatTokenizer(["甲乙丙丁資料答え<|end|>"])

    def test_response_mask_keeps_first_character_and_turn_end(self):
        tok = self.tokenizer
        messages = [
            {"role": "user", "content": "甲"},
            {"role": "assistant", "content": "乙"},
            {"role": "user", "content": "丙"},
            {"role": "assistant", "content": "丁"},
        ]
        row = {"context": "資料", "messages": messages}
        ids, labels = encode_conversation(tok, row)
        self.assertEqual(ids[0].item(), BOS)
        self.assertEqual([i for i in labels.tolist() if i != IGNORE], [tok.ids["乙"], tok.eot, tok.ids["丁"], tok.eot])
        for i in range(1, len(labels)):
            if labels[i] in (tok.ids["乙"], tok.ids["丁"]):
                self.assertEqual(ids[i - 1].item(), tok.ids[ROLE_PIECES["assistant"]])
        full_ids, full_labels = encode_conversation(tok, row, response_only=False)
        self.assertTrue(torch.equal(full_ids, full_labels))

    def test_text_cannot_encode_an_end_marker_as_a_control_id(self):
        tok = self.tokenizer
        self.assertNotIn(tok.eot, tok.encode("<|end|>"))
        self.assertEqual(tok.decode(tok.encode("<|end|>")), "<|end|>")

    def test_reply_drops_old_pairs_and_keeps_context(self):
        tok = self.tokenizer
        model = RecordingModel(18, len(tok), [tok.ids["答"], tok.eot])
        messages = [
            {"role": "user", "content": "甲"},
            {"role": "assistant", "content": "乙"},
            {"role": "user", "content": "丙"},
            {"role": "assistant", "content": "丁"},
            {"role": "user", "content": "甲"},
        ]
        response = reply(model, tok, messages, context="資料", max_new=2)
        expected = [BOS, *tok.message("context", "資料"), *tok.message("user", "丙"),
                    *tok.message("assistant", "丁"), *tok.message("user", "甲"), tok.ids[ROLE_PIECES["assistant"]]]
        self.assertEqual(model.inputs, [expected, expected + [tok.ids["答"]]])
        self.assertEqual((response.text, response.stop, response.dropped_pairs), ("答", "eot", 1))

    def test_reply_rejects_oversize_latest_message(self):
        model = RecordingModel(8, len(self.tokenizer), [])
        with self.assertRaisesRegex(ValueError, "generation budget"):
            reply(model, self.tokenizer, [{"role": "user", "content": "甲" * 6}], max_new=2)
        self.assertEqual(model.inputs, [])


if __name__ == "__main__":
    unittest.main()
