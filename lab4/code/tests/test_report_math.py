"""Check the five equations in report.pdf against the actual modules, without data."""
import unittest

import torch
from torch.nn import functional as F

from nmt.core import objective
from nmt.gru import GRUSeq2Seq
from nmt.transformer import MultiHeadAttention, Transformer


class ReportMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            cls.gru = GRUSeq2Seq("B", vocab_size=13).eval()
            cls.transformer = Transformer(vocab_size=13).eval()
        cls.src = torch.tensor([[2, 4, 5, 3, 0]])
        cls.prefix = torch.tensor([[2, 6, 7]])
        cls.gold = torch.tensor([[6, 7, 3]])

    @torch.no_grad()
    def test_1_parallel_and_prefix_probabilities(self):
        # Score the same target, including EOS, by two independently shaped paths.
        for model in (self.gru, self.transformer):
            with self.subTest(model=type(model).__name__):
                state = model.encode(self.src)
                full = model.decode(self.prefix, state).log_softmax(-1)
                joint = full.gather(-1, self.gold[..., None]).sum()
                steps = [model.decode(self.prefix[:, :i+1], state)[0, -1].softmax(0)[tok]
                         for i, tok in enumerate(self.gold[0])]
                torch.testing.assert_close(torch.stack(steps).prod().log(), joint)

    def test_2_smoothed_loss_without_padding(self):
        logits = torch.arange(24, dtype=torch.float64).view(2, 3, 4) / 5
        labels = torch.tensor([[1, 2, 3], [2, 3, 0]])
        q = 0.9 * F.one_hot(labels, 4).double() + 0.1 / 4
        manual = -(q * logits.log_softmax(-1)).sum(-1)[labels.ne(0)].mean()
        torch.testing.assert_close(objective(logits, labels, smoothing=0.1), manual)

    @torch.no_grad()
    def test_3_gate_order_and_state_update(self):
        layer = self.gru.decoder[0]
        _, initial, _ = self.gru.encode(self.src)
        old = initial[:, 0]
        u = self.gru._embed(self.prefix[:, :1])[:, 0]
        xr, xz, xn = F.linear(u, layer.weight_ih_l0, layer.bias_ih_l0).chunk(3, -1)
        hr, hz, hn = F.linear(old, layer.weight_hh_l0, layer.bias_hh_l0).chunk(3, -1)
        r, z = (xr + hr).sigmoid(), (xz + hz).sigmoid()
        candidate = (xn + r * hn).tanh()
        expected = (1 - z) * candidate + z * old
        _, actual = layer(u[:, None], old[None])
        torch.testing.assert_close(actual[0], expected)

    @torch.no_grad()
    def test_4_luong_read_and_output_projection(self):
        memory, initial, valid = state = self.gru.encode(self.src)
        h = self.gru._embed(self.prefix)
        for i, layer in enumerate(self.gru.decoder):
            h, _ = layer(h, initial[:, i].unsqueeze(0))
        logits, att = self.gru.decode(self.prefix, state, return_attention=True)
        keys = memory[0, valid[0]]
        for t, s in enumerate(h[0]):
            a = (keys @ s).softmax(0)
            torch.testing.assert_close(att[0, t, valid[0]], a)
            self.assertEqual(att[0, t, ~valid[0]].sum().item(), 0)
            c = a @ keys
            fused = self.gru.fusion(torch.cat([s, c])).tanh()
            torch.testing.assert_close(logits[0, t], self.gru.embedding.weight @ fused)

    @torch.no_grad()
    def test_5_masked_scaled_attention_per_head(self):
        model = self.transformer
        layer = model.decoder[0].cross_attn
        self.assertIsInstance(layer, MultiHeadAttention)
        memory, valid = model.encode(self.src)
        q = model._embed(self.prefix)
        actual, weights = layer(q, memory, valid[:, None, None, :])
        keys = memory[0, valid[0]]
        merged = []
        for h in range(4):
            part = slice(h * 64, (h + 1) * 64)
            raw = layer.q(q[0])[:, part] @ layer.k(keys)[:, part].T
            a = (raw / (64 ** 0.5)).softmax(-1)
            torch.testing.assert_close(weights[0, h][:, valid[0]], a)
            merged.append(a @ layer.v(keys)[:, part])
        torch.testing.assert_close(actual[0], layer.out(torch.cat(merged, -1)))
        self.assertEqual(weights[..., -1].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
