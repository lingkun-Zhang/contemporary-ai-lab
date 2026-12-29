import unittest

import torch
from torch.nn import functional as F

from nmt import final8_lag as lag
from nmt.readout_model import Readout


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            cls.models = {v: Readout(v).eval() for v in ('B','S')}
        cls.models['S'].load_state_dict(cls.models['B'].state_dict())
        cls.src = torch.tensor([[2,7,3,0,0],[2,4,5,6,3]])
        cls.prefix = torch.tensor([[2,8,9,0],[2,10,11,12]])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.inference_mode()
    def test_scaled_identity_and_interventions(self):
        native = {}
        for v, net in self.models.items():
            state = net.encode(self.src)
            original_logits, weights = net.decode(self.prefix,state,True)
            native[v] = weights
            for name, amount in lag.CONDITIONS.items():
                probe = lag.LagReadout(net, amount)
                lag.check_probe(probe, self.src, self.prefix)
                logits, att = probe.decode(self.prefix, state, True)
                torch.testing.assert_close(att, lag.mix_weights(weights,state[2],amount),rtol=0,atol=0)
                if name == 'original':
                    torch.testing.assert_close(logits, original_logits, rtol=0,atol=0)
                elif name != 'uniform':
                    torch.testing.assert_close(logits[:,0],original_logits[:,0],rtol=0,atol=0)
                    self.assertFalse(torch.equal(logits[:,1:],original_logits[:,1:]))
        self.assertFalse(torch.equal(native['B'],native['S']))

    def test_wrong_temperature(self):
        net = self.models['S']
        original = net.multiplier
        try:
            net.multiplier = 1.
            with self.assertRaises(ValueError):
                lag.LagReadout(net, 0.)
        finally:
            net.multiplier = original

    def test_entropy_and_valid_targets(self):
        w = torch.tensor([[[1.,0.,0.],[.5,.5,0.],[0.,0.,1.]]])
        valid = torch.tensor([[True,True,False]])
        labels = torch.tensor([[7,3,0]])
        rows = lag.token_stats(w, valid, labels, torch.tensor([1.,2.,9.]))
        expected = torch.tensor([[0.,1.,0.,1.],[1.,.5,.5,2.]],dtype=torch.double)
        torch.testing.assert_close(rows,expected)

    @torch.inference_mode()
    def test_teacher_log_loss(self):
        from nmt.data import Pair
        pairs = [Pair(i,'','',x[x.ne(0)],torch.cat((y[y.ne(0)],torch.tensor([3]))))
                 for i,(x,y) in enumerate(zip(self.src,self.prefix),1)]
        net = self.models['S']
        x, p, labels = lag.collate(pairs,[0,1],'cpu')
        nll = F.cross_entropy(net(x,p).flatten(0,1),labels.flatten(),ignore_index=0)
        stats, tokens = lag.teacher(lag.LagReadout(net,0.), pairs,'cpu')
        self.assertEqual(len(tokens),7)
        self.assertAlmostEqual(stats['val_nll'], nll.item(),places=5)
        uniform, _ = lag.teacher(lag.LagReadout(net,None), pairs,'cpu')
        self.assertAlmostEqual(uniform['entropy'],1.,places=6)
        self.assertAlmostEqual(uniform['tv'],0.)

    def test_correlation_excludes_first_and_centers_by_sentence(self):
        original = torch.tensor([[0,0,0,5],[.9,.3,.3,1],[.7,.4,.5,2],
                                 [0,0,0,5],[.4,.7,.2,3],[.2,.8,.4,2]],dtype=torch.double)
        moved = original.clone()
        moved[:,3] += torch.tensor([0,1,2,0,6,7])
        row = lag.associations(original,moved,[3,3])
        self.assertEqual(row['steps'],4)
        for k,d in zip(lag.ATT,(-1.,1.,1.)):
            self.assertAlmostEqual(row[k],d)
        moved[0,3] += 1.
        with self.assertRaises(AssertionError):
            lag.associations(original,moved,[3,3])

    def test_seed_contrast(self):
        rows = [dict(variant=v,seed=s,condition=c,**{k:int(v=='S')*s for k in lag.METRICS})
                for v in lag.VARIANTS for s in (17,29) for c in lag.CONDITIONS]
        result = lag.paired(rows,(17,29))
        self.assertEqual(result[0]['mean'],23)
        self.assertEqual(result[0]['increases'],2)
        self.assertEqual(result[0]['p_sign'],.5)
        with self.assertRaises(ValueError):
            lag.paired(rows[1:],(17,29))


if __name__ == '__main__':
    unittest.main()
