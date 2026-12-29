import unittest

import torch
from torch.nn import functional as F

from nmt.gru import GRUSeq2Seq


class TestGRU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.src = torch.tensor([[2, 4, 3, 0, 0], [2, 5, 6, 7, 3]])
        cls.tgt = torch.tensor([[2, 8, 9], [2, 10, 11]])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_paired_initialization_and_budget(self):
        torch.manual_seed(17)
        base = GRUSeq2Seq("A")
        self.assertEqual(sum(p.numel() for p in base.parameters()), 6_036_224)
        for mode in ("U", "B"):
            torch.manual_seed(17)
            other = GRUSeq2Seq(mode)
            torch.testing.assert_close(other.state_dict(), base.state_dict(), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            GRUSeq2Seq("C")

    @torch.no_grad()
    def test_packed_endpoints_and_masked_context(self):
        for mode in ("A", "U", "B"):
            with self.subTest(mode=mode):
                model = GRUSeq2Seq(mode, vocab_size=16).eval()
                memory, initial, valid = state = model.encode(self.src)
                for i, length in enumerate([3, 5]):
                    torch.testing.assert_close(memory[i, length - 1, :224], initial[i, -1, :224])
                    torch.testing.assert_close(memory[i, 0, 224:], initial[i, -1, 224:])
                logits, w = model.decode(self.tgt, state, return_attention=True)
                # Compare a single unpadded sequence to its row in an unsorted batch.
                single = model(self.src[:1, :3], self.tgt[:1])
                torch.testing.assert_close(logits[:1], single, atol=1e-6, rtol=1e-5)
                if mode == "A":
                    self.assertIsNone(w)
                    continue
                self.assertEqual(tuple(w.shape), (2, 3, 5))
                self.assertEqual(w[0, :, 3:].count_nonzero().item(), 0)
                torch.testing.assert_close(w.sum(-1), torch.ones(2, 3))
                if mode == "U":
                    expected = valid.float() / valid.sum(1, keepdim=True)
                    torch.testing.assert_close(w, expected[:, None].expand_as(w))
                else:
                    self.assertFalse(torch.allclose(w[:, 0], w[:, 1]))

    @torch.no_grad()
    def test_causal_prefix_and_reusable_batch_first_state(self):
        for mode in ("A", "U", "B"):
            with self.subTest(mode=mode):
                model = GRUSeq2Seq(mode, vocab_size=16).eval()
                state = model.encode(self.src)
                original = tuple(t.clone() for t in state)
                logits = model.decode(self.tgt, state)
                prefix = model.decode(self.tgt[:, :2], state)
                torch.testing.assert_close(logits[:, :2], prefix)
                indices = torch.tensor([1, 0, 1])
                reordered = model.decode(self.tgt[indices], tuple(t[indices] for t in state))
                torch.testing.assert_close(reordered, logits[indices])
                torch.testing.assert_close(state, original)

    def test_finite_gradients(self):
        labels = torch.tensor([[8, 9, 3], [10, 11, 3]])
        for mode in ("A", "U", "B"):
            with self.subTest(mode=mode):
                model = GRUSeq2Seq(mode, vocab_size=16)
                logits = model(self.src, self.tgt)
                loss = F.cross_entropy(logits.transpose(1, 2), labels)
                loss.backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(param.grad.isfinite().all(), name)
                    self.assertGreater(param.grad.abs().sum().item(), 0.0, name)


if __name__ == "__main__":
    unittest.main()
