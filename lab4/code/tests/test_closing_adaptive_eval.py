import unittest
from unittest.mock import patch

import numpy as np
import torch

from nmt import closing_adaptive_eval as ev
from tools.evaluate import metrics


def row(line,hyp,reference="a red dog stands on the grass"):
    return dict(line=line,de="Ein Hund",reference=reference,hypothesis=hyp,ended=True)


class AdaptiveEvaluation(unittest.TestCase):
    def test_corpus_counts_and_paired_changes(self):
        native=[row(1,"a red red dog stands"),row(2,"a large dog"),
                row(3,"a dog stands"),row(4,"a dog stands")]
        updated=[row(1,"a red dog stands on the grass"),row(2,"a big big dog"),
                 row(3,"a dog stands"),row(4,"")]
        old=[.88,.67,.82,0.]
        pairs={(r["hypothesis"],r["reference"]):x for r,x in zip(updated,[.99,.65,.82,0.])}
        del pairs["a dog stands",native[0]["reference"]]
        out,examples,_,f1=ev.compare({},updated,native,old,pairs)
        expected=metrics([r["hypothesis"] for r in updated],
                         [r["reference"] for r in updated],torch.tensor(f1,dtype=torch.float64))
        for name in (*ev.METRICS,"length_ratio_13a"):
            self.assertAlmostEqual(expected[name],out[name],places=10)
        self.assertEqual([r["line"] for r in examples],[1,2,4])
        self.assertEqual((out["fixed"],out["introduced"],out["changed_clean"]),(1,1,2))
        self.assertEqual((out["better"],out["worse"],out["tied"]),(1,1,1))
        self.assertEqual((out["changed_clean_worse"],out["empty"]),(1,1))
        self.assertEqual(out["adjacent"],1)

    def test_no_rescoring_identical_pairs(self):
        a=row(1,"hi hi")
        b=row(1,"hi")
        raw,items,_,scores=ev.compare({},[a],[a],[.6],{})
        self.assertEqual((raw["changed"],items,scores),(0,[],[.6]))
        self.assertEqual(ev.score_bert([]),([],0))
        src=({"native":[a],"hard":[b],"adaptive":[b]},[.6],{})
        self.assertEqual(ev.changed_pairs({0:src,1:src}),[("hi",a["reference"])])

    def test_paired_bootstrap(self):
        # Every resample has the same per-seed difference.
        counts=np.full((2,8,10,10),2)
        counts[1,:,:,2:6]=1
        np.testing.assert_allclose(ev.joint_ci(counts,200),[50.,50.],rtol=0,atol=1e-10)
        identical=np.concatenate((counts[:1],counts[:1]),axis=0)
        self.assertEqual(ev.joint_ci(identical,200),[0.,0.])

    def test_two_predefined_tests_only(self):
        rows=[]
        c={}
        for split,v,d,m,s in ev.product(ev.SPLITS,ev.VARIANTS,ev.DECODE,ev.METHODS,ev.SEEDS):
            r=dict(split=split,variant=v,decoder=d,method=m,seed=s,n=ev.SPLITS[split],
                   **{k:0 for k in ev.FIELDS})
            r["BLEU-4"]=1 if m=="adaptive" else 0
            rows.append(r)
            c[d,m,s]=np.ones((10,10))
        with patch.object(ev,"joint_ci",return_value=(.5,1.5)):
            means,diffs,tests=ev.aggregate(rows,c)
        self.assertEqual(len(means),40)
        self.assertEqual(len(tests),2)
        self.assertTrue(all(r["p_holm"]==.015625 for r in tests))
        self.assertTrue(all(r["p_sign"]=="" for r in diffs if not r["primary"]))
        self.assertEqual({r["base_method"] for r in diffs if r["method"]=="adaptive"},
                         {"fixed","native","dedup","hard"})
        self.assertTrue(all(r["mean"]==1 for r in tests))
