import unittest

import torch

from nmt import closing_perturb as p
from nmt.readout_model import Readout
from nmt.search import generate


class Matching(unittest.TestCase):
    def test_boundary_and_padding(self):
        v=torch.tensor([[1,1,1,0],[1,1,1,1]],dtype=torch.bool)
        x=torch.tensor([[.4,.3,.3,0],[.4,.3,.2,.1]])
        torch.testing.assert_close(p.shift(x,v,True),torch.tensor([[.7,.3,0.,0.],[.7,.2,.1,0.]]))
        torch.testing.assert_close(p.shift(x,v,False),torch.tensor([[0.,.4,.6,0.],[0.,.4,.3,.3]]))

    def test_common_tv_including_zero(self):
        a=torch.tensor([[[1.,0.],[.8,.2]],[[.5,.5],[.6,.4]]])
        b=torch.tensor([[[.5,.5],[.8,.2]],[[.4,.6],[.1,.9]]])
        feasible=p.tv(a,b)
        shared=feasible.amin(0).clamp_max(.25)
        result=p.interpolate(a,b,shared,feasible)
        torch.testing.assert_close(p.tv(result,a),torch.tensor([[.1,0.],[.1,0.]]))
        torch.testing.assert_close(result.sum(-1),torch.ones((2,2)))

    def test_common_random_field(self):
        valid=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
        a=p.noise(valid,1)
        self.assertTrue(torch.equal(a,p.noise(valid,1)))
        self.assertFalse(torch.equal(a,p.noise(valid,2)))
        self.assertTrue((a[:,0,:,2]==0).all())
        torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))

    @torch.inference_mode()
    def test_trajectory(self):
        torch.set_num_threads(2)
        torch.manual_seed(2501)
        models=[Readout(v,dropout=0.).eval() for v in p.MODELS]
        src=torch.tensor([[2,56,8,9,3],[2,21,7,3,0]])
        states=[net.encode(src) for net in models]
        rand=p.noise(states[0][-1],0)
        en=torch.tensor([[2,11,17,31],[2,11,28,3]])
        labels=torch.tensor([[11,17,31,3],[11,28,3,0]])
        raw,err=p.teacher(models,states,en,labels,rand)
        self.assertLess(float(err.max()),p.TOL)
        self.assertEqual(raw['first'].sum(),2)
        for i in range(2):
            for d in p.DOSES:
                r=raw[f"{i}_{int(d*100)}_loss"][:,raw["first"]]
                self.assertTrue((r==raw['baseline'][i,raw['first']]).all())
        codes,amt,cnt,err=p.greedy(models,states,rand)
        self.assertLess(float(err.max()),p.TOL)
        for i in range(2):
            ids=generate(models[i],src,max_len=p.N)
            for x,y in zip(codes[i][-1],ids.tolist()):
                self.assertEqual([t for t in x if t],[t for t in y if t])
            for x in codes[i]:
                self.assertEqual([t[0] for t in x],ids[:,0].tolist())
