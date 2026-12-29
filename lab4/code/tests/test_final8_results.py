import unittest
from unittest.mock import patch
import numpy as np
from sacrebleu.metrics import BLEU

from nmt.final8 import check_output
from nmt.paired import sentence_counts
from nmt.final8_results import compute_stats, draws, paired_summary


class SupplementalEvaluation(unittest.TestCase):
    def test_metrics(self):
        refs=["A man is walking with his dog.", "Two cats run up the stairs."]
        hyps=["A man is walking with his hat.", "Two dogs run down the stairs."]
        totals=sentence_counts(BLEU(),hyps,refs).sum(0)
        actual=compute_stats(np.r_[totals,1.4,1.6],2)
        expected=[BLEU(max_ngram_order=n).corpus_score(hyps,[refs]).score for n in (1,2,4)]
        np.testing.assert_allclose(actual,expected+[.7,.8],rtol=1.e-10)

    def test_draws_pair_the_same_rows_and_seeds(self):
        stats=np.random.default_rng(5).uniform(1.,5.,size=(1,8,36,12))
        with patch("nmt.final8_results.REPLICATES",100):
            both,sent=draws(np.repeat(stats,2,axis=0),np.random.default_rng(892))
        for d in (both,sent):
            self.assertEqual(d.shape,(100,2,5))
            np.testing.assert_array_equal(d[:,0],d[:,1])

    def test_paired_seed_summary(self):
        r=paired_summary([1.]*3+[2.]*5)
        self.assertEqual((r["positive"],r["negative"],r["p_sign"]),(8,0,1/128))
        self.assertEqual((r["old3"],r["additional5"]),(1.,2.))
        self.assertEqual(paired_summary([0.]*8)["p_sign"],1.)

    def test_missing_translation_is_rejected(self):
        with self.assertRaises(AssertionError):
            check_output([], [object()])
