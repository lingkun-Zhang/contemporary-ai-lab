import unittest

import torch

from nmt.attention_lag import CONDITIONS, DelayedReadout, adjacent_word, check_probe, mix_weights
from nmt.gru import GRUSeq2Seq


class AttentionLagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            cls.base = GRUSeq2Seq("B", vocab_size=16).eval()
        cls.src = torch.tensor([[2, 7, 3, 0, 0], [2, 4, 5, 6, 3]])
        cls.prefix = torch.tensor([[2, 8, 9, 10], [2, 10, 11, 12]])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_causal_nonrecursive_lag(self):
        w = torch.eye(3)[None]
        valid = torch.ones((1, 3), dtype=torch.bool)
        prior = w[:, [0, 0, 1]]
        torch.testing.assert_close(mix_weights(w, valid, 0), w)
        torch.testing.assert_close(mix_weights(w, valid, .5), (w + prior) / 2)
        torch.testing.assert_close(mix_weights(w, valid, 1), prior)
        with self.assertRaises(ValueError):
            mix_weights(w, valid, 1.1)

    @torch.inference_mode()
    def test_zero_lag_logit_identity_and_padding(self):
        logits = self.base(self.src, self.prefix)
        state = self.base.encode(self.src)
        for lag in CONDITIONS.values():
            probe = DelayedReadout(self.base, lag)
            check_probe(probe, self.src, self.prefix)
            y, w = probe.decode(self.prefix, state, return_attention=True)
            torch.testing.assert_close(y[:, :2], probe(self.src, self.prefix[:, :2]))
            if lag is None:
                valid = self.src.ne(0)
                expected = valid.float() / valid.sum(dim=-1, keepdim=True)
                torch.testing.assert_close(w, expected[:, None].expand_as(w))
            else:
                torch.testing.assert_close(y[:, 0], logits[:, 0], rtol=0, atol=0)
                if lag == 0:
                    torch.testing.assert_close(y, logits, rtol=0, atol=0)
                else:
                    self.assertFalse(torch.equal(y[:, 1:], logits[:, 1:]))
        torch.testing.assert_close(self.base(self.src, self.prefix), logits, rtol=0, atol=0)

    def test_adjacent_word(self):
        self.assertTrue(adjacent_word("A little little girl."))
        self.assertTrue(adjacent_word("Girl, girl!"))
        self.assertFalse(adjacent_word("A girl with a sandwich."))
        self.assertFalse(adjacent_word(""))

    def test_expected_readout(self):
        with self.assertRaises(ValueError):
            DelayedReadout(GRUSeq2Seq("U", vocab_size=16).eval(), .5)
