import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

from nmt.paired import (MODELS, SEED, RESAMPLES, compare, corpus_bleu, length_contrasts,
                        load_aligned, sentence_counts)


class PairedTests(unittest.TestCase):
    refs = ["Two dogs run in the park.", "It is John's red bag.", "Two men.", "Hi"]
    hyps = ["Two dogs run in a park.", "John, with a bag.", "", "Hi"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        for model in MODELS:
            (self.run / model).mkdir()
            (self.run / model / "best.json").write_text('{"epoch": 3}', encoding="utf-8")
            self.write_rows(model)

    def write_rows(self, model, field=None, value=None):
        folder = self.run / "eval" / "val_b1_a0" / model
        folder.mkdir(parents=True, exist_ok=True)
        predictions = self.refs if model == "B" else self.hyps
        rows = [dict(line=i, de=f"source {i}", reference=r, hypothesis=h)
                for i, (r, h) in enumerate(zip(self.refs, predictions), 1)]
        if field:
            rows[0][field] = value
        (folder / "predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_pooled_bleu_matches_sacrebleu_on_resampled_corpora(self):
        metric = BLEU()
        counts = sentence_counts(metric, self.hyps, self.refs)
        for ids in ([2], [1, 1, 3], [3, 0, 2, 0], [0, 1, 2, 3]):
            expected = metric.corpus_score([self.hyps[i] for i in ids],
                                           [[self.refs[i] for i in ids]]).score
            self.assertAlmostEqual(corpus_bleu(counts[ids]), expected, places=12)

    def test_paired_draws_and_percentiles(self):
        report = compare(self.run)
        self.assertEqual(report, compare(self.run))
        self.assertEqual(report["comparisons"]["U-A"],
                         {"delta": 0, "ci95": [0, 0], "contains_zero": True})
        self.assertGreater(report["comparisons"]["B-U"]["delta"], 0)
        metric = BLEU()
        draws = np.random.default_rng(SEED).integers(4, size=(RESAMPLES, 4))
        gaps = []
        for ids in draws:
            refs = [self.refs[i] for i in ids]
            hyps = [self.hyps[i] for i in ids]
            gaps.append(metric.corpus_score(refs, [refs]).score
                        - metric.corpus_score(hyps, [refs]).score)
        np.testing.assert_allclose(report["comparisons"]["B-A"]["ci95"],
                                   np.percentile(gaps, [2.5, 97.5]), atol=1e-10)

    def test_length_interaction_has_correct_direction(self):
        refs = ["One two three four five."] * 2
        gold = sentence_counts(BLEU(), refs, refs)
        other = sentence_counts(BLEU(), [refs[0], "Different."], refs)
        results = length_contrasts(["Ein Wort", "lang " * 14], dict(A=gold, U=other, B=gold))
        contrast = results["long_minus_short"]
        self.assertEqual(contrast["B-A"]["delta"], 0)
        self.assertAlmostEqual(contrast["B-U"]["delta"], 100.)
        self.assertFalse(contrast["B-U"]["contains_zero"])
        self.assertEqual(results["≥14"]["count"], 1)

    def test_alignment_and_validation_only(self):
        for field, value in [("line", 7), ("de", "different source"), ("reference", "other")]:
            self.write_rows("C", field, value)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_aligned(self.run, "val_b1_a0")
        self.write_rows("A", "line", 2)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            load_aligned(self.run, "val_b1_a0")
        with self.assertRaisesRegex(ValueError, "validation folder"):
            load_aligned(self.run, "test_b1_a0")


if __name__ == "__main__":
    unittest.main()
