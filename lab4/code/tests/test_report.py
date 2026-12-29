import unittest
from nmt.report import training_summary
from nmt.paper_curves import summary


class EfficiencyTest(unittest.TestCase):
    def test_shorter_control_run(self):
        # A re-run on different hardware can trigger early stopping sooner.
        log = [dict(epoch=i, step=454*i, train_seconds=16, train_loss=4., val_nll=3.,
                    bleu4=20+i, clip_fraction=.5, grad_norm=i, cumulative_train_sec=16*i)
               for i in range(1, 10)]
        record = summary("B_original", [log, log[:5], log[:7]], 23, 21)
        self.assertEqual(record["common_epoch"], 5)
        self.assertEqual(record["grad_epochs"], 5)
        self.assertEqual(record["mean_grad_norm"], 3)
        self.assertEqual(record["common_bleu4"], 25)
        self.assertIsNone(record["median_train_sec_to_27"])

    def test_shared_steps_and_first_hit(self):
        def epoch(k, bleu, nll):
            return dict(epoch=str(k), step=str(k * 10), bleu4=str(bleu), val_nll=str(nll),
                        train_seconds="20", target_tokens="1000", cumulative_train_sec=str(k * 20))

        log = [epoch(1, 24., 3.), epoch(2, 27., 2.), epoch(3, 27., 1.9)]
        a, u = training_summary(dict(A=log, U=log[:2]))
        self.assertEqual(a["common_steps"], u["common_steps"])
        self.assertEqual(a["common_steps"], 20)
        self.assertEqual(a["best_epoch"], 3)
        self.assertEqual(a["first_bleu27_sec"], 40.)
        self.assertIsNone(u["first_bleu30_sec"])
        self.assertEqual(a["target_tokens_sec"], 50.)
        self.assertEqual(u["best_train_sec"], 40.)
        with self.assertRaises(ValueError):
            training_summary(dict(A=[dict(log[0], cumulative_train_sec="19")]))
