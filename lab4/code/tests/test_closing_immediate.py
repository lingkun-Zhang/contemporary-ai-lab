import unittest
from types import SimpleNamespace
import numpy as np

import torch

from nmt import closing_immediate as it
from nmt.closing_immediate_summary import scalars,summarize_item
from nmt.readout_model import Readout


class Immediate(unittest.TestCase):
    def test_sentence_final_position_in_actual_spelling(self):
        sp=SimpleNamespace(id_to_piece=lambda i:{2:"<s>",3:"</s>",6:"▁A",7:"▁man"}[i],
                           decode=lambda ids:"A")
        pair=SimpleNamespace(line=4,target=torch.tensor([2,6,7,3]))
        self.assertEqual(it.positions([pair],sp),[dict(line=4,step=2,flat=1,prev=6,gold=7,
                                                    previous="A",correct="man",prefix="A")])

    def test_switch_denominators_and_word_boundary(self):
        def trial(top):
            return summarize_item(np.array([5,6,7]),np.array([7,5,6]),
                                  np.array([.3,.2,.1]),np.array([.4,.5,.6]),
                                  np.full(3,.5),np.full(3,.3),np.array([1.,.5,0.]),
                                  np.array(top),np.array([True,True,False]))
        r=scalars(trial([7,6,7]),trial([5,5,6]),np.ones(3)/3,np.ones(3,dtype=bool))
        self.assertAlmostEqual(r["switch"],1.)
        self.assertAlmostEqual(r["switch_all"],2/3)
        self.assertAlmostEqual(r["word_switch"],.5)
        self.assertAlmostEqual(r["word"],.4/3)
        self.assertEqual(r["top1_lost"],1)
        self.assertEqual(r["correct_switch_n"],2)

    def test_whole_different_words(self):
        self.assertTrue(it.eligible("▁this","▁bus","▁passes"))
        self.assertTrue(it.eligible("▁the","▁bus","<eos>"))
        for words in (("▁that","▁That","▁is"),("▁the","▁work","er"),
                      ("▁a","▁word","."),("ing","▁and","▁a"),("▁a","▁3","▁men")):
            self.assertFalse(it.eligible(*words))

    def test_probabilities(self):
        z=torch.tensor([[80.,1.,90.,2.,4.,5.,6.]])
        got=it.measure(z,torch.tensor([5]),torch.tensor([6]),
                       torch.tensor([[i,4 if i==5 else 0] for i in range(7)]))
        p=torch.tensor([1.,2.,4.,5.,6.]).softmax(-1)
        torch.testing.assert_close(got["correct"],p[4:5])
        torch.testing.assert_close(got["repeat"],p[3:4])
        torch.testing.assert_close(got["folded"],p[2:4].sum().view(1))
        torch.testing.assert_close(got["conditional"],(p[3]/(1-p[4])).view(1))
        self.assertEqual(int(got["top"][0]),6)
        self.assertGreater(got["raw_nll"].item(),80.)

    @torch.inference_mode()
    def test_no_lookahead_and_repeated_prefix(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(301)
        models=[Readout(v,dropout=0.).eval() for v in it.cp.MODELS]
        src=torch.tensor([[2,7,5,18,3],[2,55,23,3,0]])
        pre=torch.tensor([[2,11,31,4,7],[2,22,7,9,8]])
        y=torch.tensor([[11,31,4,7,3],[22,7,9,8,3]])
        mask=torch.zeros_like(pre,dtype=torch.bool)
        mask[:,1:3]=True
        aliases=torch.arange(8192).view(-1,1)
        boundary=torch.arange(8192)%2==1
        out,err=it.probe(models,src,pre,y,mask,0,aliases,boundary)
        self.assertLess(float(err.max()),it.cp.TOL)
        self.assertEqual(out["repeat"].shape,(2,31,4))
        for i,net in enumerate(models):
            state=net.encode(src)
            # Once the same previous token is forced, reference and modified reads
            # must give the same next native distribution.
            for j,(b,t) in enumerate(mask.nonzero().tolist()):
                prefix=torch.cat([pre[b,:t+1],pre[b,t:t+1]])[None]
                st=tuple(x[b:b+1] for x in state)
                z=net.decode(prefix,st)[:,-1]
                prob=it.permitted(z).softmax(-1)[0,boundary].sum()
                self.assertAlmostEqual(float(out["stop_prob"][i,j]),float(prob),places=5)
        other=pre.clone()
        other[:,3:]+=10
        out2,_=it.probe(models,src,other,y,mask,0,aliases,boundary)
        for k in ("repeat","correct","stop_prob","top","conditional"):
            torch.testing.assert_close(torch.tensor(out[k]),torch.tensor(out2[k]))
