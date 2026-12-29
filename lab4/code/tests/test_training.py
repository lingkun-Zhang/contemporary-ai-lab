"""Checks for shared batch construction, loss, selection and checkpoint reload."""
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from nmt.core import build, objective
from nmt.data import BOS, EOS, PAD, Pair, batch_ids, collate, load_pairs
from nmt.inference import restore
from nmt.train import learning_rate
from nmt.evaluate import search_settings


class TrainingTest(unittest.TestCase):
    def test_distinct_search_settings(self):
        self.assertEqual(search_settings([1, 4], [0., .6]), [(1, 0.), (4, 0.), (4, .6)])
        for beams, alphas in (([1, 1], [0]), ([4], [0, 0]), ([4], [-.1]), ([4], [float("nan")])):
            with self.assertRaises(ValueError):
                search_settings(beams, alphas)

    def test_shift_and_pad(self):
        a = Pair(1, "a", "b", torch.tensor([2, 4, 3]), torch.tensor([2, 6, 7, 3]))
        b = Pair(2, "c", "d", torch.tensor([2, 8, 5, 3]), torch.tensor([2, 9, 3]))
        src, prefix, labels = collate([a, b], [1, 0], "cpu")
        self.assertEqual(src.tolist(), [[2, 8, 5, 3], [2, 4, 3, PAD]])
        self.assertEqual(prefix.tolist(), [[BOS, 9, PAD], [BOS, 6, 7]])
        self.assertEqual(labels.tolist(), [[9, EOS, PAD], [6, 7, EOS]])
        logits = torch.randn(2, 3, 16, requires_grad=True)
        for eps in (0., .1):
            loss = objective(logits, labels, smoothing=eps)
            keep = labels != PAD
            torch.testing.assert_close(loss, cross_entropy(logits[keep], labels[keep],
                                                           label_smoothing=eps))
            self.assertEqual(torch.autograd.grad(loss, logits)[0][~keep].count_nonzero(), 0)

    def test_sampling_and_epoch_coverage(self):
        # Synthetic source texts keep the unit suite runnable before downloads.
        class TinyTokenizer:
            @staticmethod
            def encode(text):
                return [5] * (1 + int(text) % 6)

        with tempfile.TemporaryDirectory() as tmp, patch("nmt.data.ROOT", Path(tmp)), \
                patch.dict("nmt.data.SIZES", {"train": 223}):
            file = Path(tmp) / "data/multi30k/train.jsonl"
            file.parent.mkdir(parents=True)
            file.write_text("".join('{"de":"%d","en":"1"}\n' % n for n in range(223)), encoding="utf8")
            sp = TinyTokenizer()
            rows = load_pairs(sp, "train", 197, 17)
            self.assertEqual([r.line for r in rows], [r.line for r in load_pairs(sp, "train", 197, 17)])
        ids = list(range(len(rows)))
        g = batch_ids(rows, 8, 17)
        self.assertEqual(g, batch_ids(rows, 8, 17))
        self.assertNotEqual(g, batch_ids(rows, 8, 18))
        self.assertEqual(sorted(i for a in g for i in a), ids)
        self.assertEqual([i for a in batch_ids(rows, 8) for i in a], ids)

    def test_schedule(self):
        self.assertEqual(learning_rate(.01, 0, 7), .01)
        self.assertEqual(learning_rate(.01, 10, 5), .005)
        self.assertEqual(learning_rate(.01, 10, 10), .01)
        self.assertEqual(learning_rate(.01, 10, 40), .005)

    @patch("nmt.inference.bpe_hash", return_value="fingerprint")
    def test_checkpoint_and_tokenizer_validation(self, _hash):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            model = build("U", .3)
            state = dict(name="U", dropout=.3, weights=model.state_dict(), bpe_hash="fingerprint")
            torch.save(state, path)
            restored, info = restore(path, "cpu")
            self.assertFalse(restored.training)
            self.assertEqual(info["name"], "U")
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
            torch.save({"bpe_hash": "other"}, path)
            with self.assertRaises(ValueError):
                restore(path, "cpu")
