import unittest
import torch
from nmt import closing_restore as r
from nmt.closing_restore_summary import indicators
from nmt.readout_model import Readout


class Tokenizer:
    @staticmethod
    def decode(ids):
        return "".join({8:" Work",9:"er",10:",",11:" worker",12:" goes",13:" Walk",14:" walk"}[i]
                       for i in ids).lstrip()


class Restoration(unittest.TestCase):
    def test_recovery_preserves_the_next_word(self):
        sample=dict(changed=True,intact=True,same_slot=False,next_eos=False,
                    next_word="fresh",remaining=False,ended=True,identical=False,native_live=True)
        self.assertEqual(indicators(sample)["clean_strict"],1)
        for case in [dict(next_word="",next_eos=True),dict(remaining=True),
                     dict(intact=False),dict(ended=False)]:
            value=indicators({**sample,**case})
            self.assertEqual(value["removed"],1)
            self.assertEqual(value["clean_strict"],0)

    def test_casefolded_fragment(self):
        sp=Tokenizer()
        self.assertEqual(r.target_event(sp,[8,9,10,11,12,3]),(3,1,"worker"))
        self.assertEqual(r.target_event(sp,[11,8,9,12,3]),(1,1,"worker"))
        self.assertIsNone(r.target_event(sp,[8,9,8,12,3]))
        self.assertFalse(r.word_outcome(sp,[8,9,8,12,3],1)["same_slot"])
        self.assertTrue(r.word_outcome(sp,[8,9,8,12,12,3],1)["remaining"])
        self.assertEqual(r.word_outcome(sp,[8,9,3],1)["next_word"],"")

    @torch.inference_mode()
    def test_original_greedy_and_neutral_branch(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(344)
        nets=[Readout(v,dropout=0.).eval() for v in r.MODELS]
        src=torch.tensor([[2,9,11,14,3],[2,12,14,3,0]])
        states=[net.encode(src) for net in nets]
        noise=r.cp.noise(states[0][-1],0)
        look=(torch.ones(8192,dtype=torch.bool),torch.arange(8192)%2==0)
        log=r.replay(nets,states,noise,look)
        original,*_=r.cp.greedy(nets,states,noise)
        self.assertEqual(log["all"].tolist(),original)
        self.assertTrue(log["verify"].all())
        self.assertLess(log["error"].max().item(),r.cp.TOL)
        self.assertTrue((log["shared"]<=log["logged"]).all())
        # Inject a fabricated previous decision in the log to allow the helper
        # to re-emit the unchanged factual token and independently replay its suffix.
        for i in (0,1):
            for path,k in ((0,1),(1,2)):
                b,t=0,1
                tok=log["ids"][i,t,path,b].item()
                if not tok:
                    continue
                log["top"][i,t,k,b]=tok
                log["ids"][i,t,path,b]=-1
                replay=r.branch(nets[i],states[i],log,i,path,[(b,t)])[b,t]
                log["ids"][i,t,path,b]=tok
                actual=log["ids"][i,t:,path,b].tolist()
                self.assertEqual(replay,[x for x in actual if x])
