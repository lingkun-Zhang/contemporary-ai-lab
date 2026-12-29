"""The B and S pair must start from exactly the same weights."""
import unittest
import torch

from nmt.core import build, seed_all
from nmt.readout_model import Readout


class ScaledPair(unittest.TestCase):
    @torch.inference_mode()
    def test_same_parameters_and_tempered_read(self):
        seed_all(29)
        b = build("B", .3).eval()
        seed_all(29)
        s = build("S", .3).eval()
        self.assertEqual(set(b.state_dict()), set(s.state_dict()))
        for name, value in b.state_dict().items():
            torch.testing.assert_close(value, s.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in s.parameters()), 6036224)
        x = torch.tensor([[2, 6, 8, 3], [2, 7, 3, 0]])
        y = torch.tensor([[2, 14], [2, 23]])
        state = b.encode(x)
        logits, raw = b.decode(y, state, return_attention=True)
        scaled, attention = s.decode(y, s.encode(x), return_attention=True)
        expected = raw.pow(448**-.5)
        expected = expected / expected.sum(-1, keepdim=True)
        torch.testing.assert_close(expected, attention)
        self.assertFalse(torch.equal(logits, scaled))
        probe = Readout("B").eval()
        probe.load_state_dict(b.state_dict())
        torch.testing.assert_close(probe(x,y), logits, rtol=0, atol=0)
