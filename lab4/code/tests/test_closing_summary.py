import unittest

from nmt.closing_summary import ARMS, SEEDS, collapse, effects, holm, reduce_seeds


class PairedAnalysis(unittest.TestCase):
    def test_holm_bound_and_monotonicity(self):
        rows=[dict(p_sign=p) for p in [.05,.04,.97]]
        holm(rows)
        self.assertEqual([r["p_holm"] for r in rows],[.12,.12,.97])
        capped=[dict(p_sign=p) for p in [.04,.60,.97]]
        holm(capped)
        self.assertEqual([r["p_holm"] for r in capped],[.12,1.,1.])

    def test_difference_of_differences(self):
        # No seed imbalance, S has the same spatial penalty on average as B.
        vals={"S":[5.,1.,3.,1.,5.,6.], "B":[3.,2.,2.,1.,1.,1.]}
        rows=[dict(dose=.25,variant=v,seed=s,sample="all",arm=k,delta_nll=x+s*.1)
              for v in vals for s in SEEDS for k,x in zip(ARMS,vals[v])]
        expanded=collapse(rows)
        self.assertEqual(len(reduce_seeds(expanded)),2*(len(ARMS)+2))
        p={r["term"]:r for r in effects(expanded,[]) if r["primary"]}
        self.assertEqual(set(p),{"lag-spatial","lag-random"})
        self.assertAlmostEqual(p["lag-spatial"]["gap_S_minus_B"],2)
        self.assertAlmostEqual(p["lag-random"]["gap_S_minus_B"],-1)
        self.assertEqual(p["lag-spatial"]["pos"],8)
        self.assertEqual(p["lag-random"]["neg"],8)
        self.assertTrue(all(item["p_holm"]==.015625 for item in p.values()))
        with self.assertRaises(AssertionError):
            collapse(rows[:-1])
