"""Tiny transition tables with exact optima and no trained weights."""

import math
import unittest

import torch

from nmt.search import BOS, EOS, PAD, generate


class Toy:
    def __init__(self):
        self.encode_calls = 0

    def encode(self, src):
        self.encode_calls += 1
        return src, src[:, 1].clone()

    def decode(self, prefix, state):
        src, tasks = state
        assert torch.equal(src[:, 1], tasks)
        assert prefix[:, 0].eq(BOS).all()
        b, length = prefix.shape
        logits = torch.full((b, length, 9), -35.0)
        # Banned tokens would win at every step without masking.
        logits[:, :, [BOS, PAD]] = 100.0
        for row, task in enumerate(tasks.tolist()):
            if task == 4:
                choices = {EOS: 1}
            elif task == 5:
                choices = {(4, 5, EOS)[min(length - 1, 2)]: 1}
            elif task == 6:
                choices = {6: 1}
            elif task == 7:
                if length == 1:
                    choices = {4: 0.55, 5: 0.45}
                elif length == 2 and prefix[row, 1].item() == 4:
                    choices = {6: 0.52, EOS: 0.48}
                else:
                    choices = {EOS: 1}
            elif task == 8:
                # 0.525 wins raw, but 0.475 wins after normalizing for length 3.
                if length == 1:
                    choices = {EOS: 0.525, 6: 0.475}
                else:
                    choices = {6 if length == 2 else EOS: 1}
            for token, prob in choices.items():
                logits[row, -1, token] = math.log(prob)
        return logits


def sources(*ids):
    return torch.tensor([[BOS, i, EOS] for i in ids])


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_eos_padding_and_unfinished_at_cap(self):
        for beam in (1, 2, 4):
            model = Toy()
            y = generate(model, sources(4, 5, 6), max_len=4, beam=beam)
            self.assertEqual(y.tolist(), [[EOS, PAD, PAD, PAD], [4, 5, EOS, PAD], [6] * 4])
            self.assertEqual(model.encode_calls, 1)
            self.assertEqual(y.dtype, torch.long)
            first = generate(model, sources(4, 5), max_len=1, beam=beam)
            self.assertEqual(first.tolist(), [[EOS], [4]])

    def test_second_branch_wins(self):
        self.assertEqual(generate(Toy(), sources(7)).tolist(), [[4, 6, EOS]])
        self.assertEqual(generate(Toy(), sources(7), beam=2).tolist(), [[5, EOS]])

    def test_length_penalty_and_batch_independence(self):
        src = sources(8, 7, 4, 5)
        for alpha in (0.0, 0.6):
            y = generate(Toy(), src, max_len=6, beam=2, alpha=alpha)
            expected = [EOS, PAD, PAD] if alpha == 0 else [6, 6, EOS]
            self.assertEqual(y[0].tolist(), expected)
            for row in range(src.size(0)):
                alone = generate(Toy(), src[row:row + 1], max_len=6, beam=2, alpha=alpha)
                self.assertEqual(y[row, :alone.size(1)].tolist(), alone[0].tolist())
                self.assertTrue(y[row, alone.size(1):].eq(PAD).all())

    def test_invalid_args(self):
        for kw in (dict(max_len=0), dict(beam=0), dict(alpha=-0.1), dict(alpha=float("nan"))):
            with self.assertRaises(ValueError):
                generate(Toy(), sources(4), **kw)


if __name__ == "__main__":
    unittest.main()
