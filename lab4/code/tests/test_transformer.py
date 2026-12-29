"""CPU checks for the actual training-time Transformer and its attention maps."""
import unittest

import torch
from torch.nn import functional as F

from nmt.transformer import MultiHeadAttention, Transformer


class TransformerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.model = Transformer(vocab_size=32, dropout=0.0).eval()
        cls.src = torch.tensor([[2, 4, 5, 3, 0], [2, 9, 3, 0, 0]])
        cls.tgt = torch.tensor([[2, 6, 7, 8], [2, 11, 0, 0]])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_budget_and_tying(self):
        model = Transformer()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 6_051_840)
        self.assertEqual(model.embedding.weight.shape, (8192, 256))
        self.assertEqual(sum(p.shape == (8192, 256) for p in model.parameters()), 1)

    @torch.no_grad()
    def test_manual_attention_known_values(self):
        # Identity projections allow a hand-computed reference for two heads.
        layer = MultiHeadAttention(4, 2, 0).eval()
        for proj in (layer.q, layer.k, layer.v, layer.out):
            proj.weight.copy_(torch.eye(4))
            proj.bias.zero_()
        x = torch.tensor([[[1., 0., 0., 2.], [0., 1., 0., 0.], [0., 0., 0., 0.]]])
        mask = torch.tensor([[[[True, False, False], [True, True, False], [False]*3]]])
        y, w = layer(x, x, mask)
        p = torch.sigmoid(torch.tensor(2 ** -0.5)).item()
        torch.testing.assert_close(y[0, 1], torch.tensor([1 - p, p, 0., 1.]))
        torch.testing.assert_close(y[0, 0], x[0, 0])
        self.assertEqual(w.masked_select(~mask).count_nonzero().item(), 0)
        torch.testing.assert_close(w.sum(-1), torch.tensor([[[1., 1., 0.], [1., 1., 0.]]]))

    @torch.no_grad()
    def test_causality_and_padding(self):
        scores = self.model(self.src, self.tgt)
        changed = self.tgt.clone()
        changed[:, 2:] = 15
        torch.testing.assert_close(scores[:, :2], self.model(self.src, changed)[:, :2])
        padded = self.model(F.pad(self.src, (0, 3)), F.pad(self.tgt, (0, 2)))
        torch.testing.assert_close(scores, padded[:, :4], atol=2e-5, rtol=2e-5)
        # Recomputing a short prefix matches the full teacher-forced pass.
        torch.testing.assert_close(scores[:, :2], self.model(self.src, self.tgt[:, :2]),
                                   atol=2e-5, rtol=2e-5)

    @torch.no_grad()
    def test_masks_and_beam_reordering(self):
        masks = {}

        def capture(name):
            def hook(mod, inputs, output):
                masks[name] = output[1]
            return hook

        handles = [attn.register_forward_hook(capture(name)) for name, attn in (
            ("src", self.model.encoder[0].self_attn),
            ("tgt", self.model.decoder[0].self_attn),
            ("cross", self.model.decoder[-1].cross_attn),
        )]
        try:
            state = self.model.encode(self.src)
            logits, attn = self.model.decode(self.tgt, state, return_attention=True)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(attn.shape, (2, 4, 5))
        torch.testing.assert_close(attn, masks["cross"].mean(1))
        self.assertEqual(masks["tgt"].triu(1).count_nonzero().item(), 0)
        for name, q, k in (("src", self.src, self.src), ("tgt", self.tgt, self.tgt),
                           ("cross", self.tgt, self.src)):
            weights = masks[name]
            self.assertEqual(weights.masked_select(k[:, None, None, :].eq(0)).count_nonzero().item(), 0)
            torch.testing.assert_close(weights.sum(-1), q.ne(0).float()[:, None].expand(-1, 4, -1))
        index = torch.tensor([1, 0, 1])
        reordered = tuple(t[index] for t in state)
        torch.testing.assert_close(self.model.decode(self.tgt[index], reordered), logits[index],
                                   atol=2e-5, rtol=2e-5)

    def test_backward(self):
        model = Transformer(vocab_size=32).train()
        logits = model(self.src, self.tgt)
        labels = torch.tensor([[6, 7, 8, 3], [11, 3, 0, 0]])
        loss = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(model.embedding.weight.grad.norm().item(), 0)


if __name__ == "__main__":
    unittest.main()
