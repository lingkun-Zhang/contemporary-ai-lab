import math
import unittest

import torch
from nmt import adaptive_decode as ad


class Pieces:
    table={4:" A",5:" man",6:" rides",7:" a",8:" bike",9:".",10:" hel",11:"met"}
    def decode(self,ids):
        return "".join(self.table[i] for i in ids).lstrip()
    def encode(self,s):
        return {"A man rides a bike.":[4,5,6,7,8,9]}[s]


class Toy:
    """Source 4 duplicates man at step 3, source 5 does not."""
    training=False
    def encode(self,src):
        return (src[:,1],)
    def decode(self,seq,state,return_attention=False):
        b,t=seq.shape
        logits=torch.full((b,t,12),-20.)
        for i,x in enumerate(seq):
            for j,last in enumerate(x.tolist()):
                chosen={2:4,4:5,5:6,6:7,7:8,8:9,9:3}.get(last,3)
                logits[i,j,chosen]=5.
                if j==2 and state[0][i]==4 and last==5:
                    logits[i,j,5]=5.2
        att=torch.zeros((b,t,3))
        att[:,:,1]=1.
        return (logits,att) if return_attention else logits


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_whole_word_trigger_and_adjacent_runs(self):
        self.assertEqual(ad.collapse("Blue BLUE, blue dog dog dog."),"Blue dog.")
        self.assertEqual(ad.collapse("A man with a blue coat."),"A man with a blue coat.")
        self.assertEqual(ad.collapse("It’s it’s loud!"),"It’s loud!")
        self.assertFalse(ad.repeated("work worker"))
        sp=Pieces()
        out=ad.unpack([4,10,11,10,11,9,3,0],sp)
        self.assertEqual(ad.token_spans(out,sp),[((1,3),(3,5))])

    def test_ignore_source_specials_and_mean_over_target_pieces(self):
        att=torch.tensor([[.5,.5,0.,0.],[.5,0.,.5,0.],[.5,.4,.1,0.]])
        content=torch.tensor([False,True,True,False])
        overlaps=ad.overlap(att,content,[((0,2),(2,3))])
        self.assertAlmostEqual(overlaps[0],.35,places=6)

    def test_rank_retains_supported_repetition_and_suppresses_overlap(self):
        def make(mass):
            return {"native":dict(**ad.ranked(-2,6,[mass]),overlaps=[mass]),
                    "dedup":dict(**ad.ranked(-3,6,[]),overlaps=[])}
        self.assertEqual(ad.select(make(.1))["adaptive"],"native")
        self.assertEqual(ad.select(make(.9))["adaptive"],"dedup")
        for m in (.1,.9):
            self.assertEqual(ad.select(make(m))["fixed"],"dedup")
            self.assertEqual(ad.select(make(m))["hard"],"dedup")
        self.assertAlmostEqual(ad.ranked(0,1,[1.])["adaptive"],-math.log(16))

    def test_prefix_block_is_source_and_prefix_specific(self):
        model=ad.PrefixBlock(Toy(),[((4,5),5),((4,6),5)])
        src=torch.tensor([[2,4,3],[2,4,3]])
        state=tuple(x.repeat_interleave(2,0) for x in model.encode(src))
        seq=torch.tensor([[2,4,5],[2,7,5],[2,4,5],[2,4,6]])
        logits=model.decode(seq,state)
        self.assertEqual(torch.isneginf(logits[:,-1,5]).tolist(),[True,False,False,True])

    def test_end_to_end_greedy_and_beam(self):
        src=torch.tensor([[2,4,3],[2,5,3]])
        for beam,alpha in ((1,0.),(4,.6)):
            out=ad.decode(Toy(),src,Pieces(),beam,alpha,cap=10,method="native")
            self.assertEqual(out,["A man man rides a bike.","A man rides a bike."])
            for method in ("adaptive","fixed","dedup","hard"):
                out=ad.decode(Toy(),src,Pieces(),beam,alpha,cap=10,method=method)
                self.assertEqual(out,["A man rides a bike."]*2)
