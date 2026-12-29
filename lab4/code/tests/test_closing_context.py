import unittest

import torch

from nmt.closing_context import match


class MatchedContext(unittest.TestCase):
    def test_shared_magnitude_is_per_position(self):
        # Two models, one native read each, two steps. One path cannot move at step 2.
        x=torch.tensor([[[[3.,4.],[1.,0.]]],[[[0.,2.],[0.,1.]]]])
        d=torch.tensor([[[[0.,2.],[1.,0.]],[[0.,4.],[0.,0.]]],
                        [[[1.,0.],[1.,1.]],[[0.,3.],[0.,1.]]]])
        for mode,radius in (("relative",.4),("absolute",1.)):
            moved,fraction,actual,error=match(x,d,mode)
            self.assertLess(float(error),1e-6)
            self.assertTrue((fraction>=0).all() and (fraction<=1).all())
            torch.testing.assert_close(actual,torch.tensor([radius,0.]).expand(2,2,2))
            torch.testing.assert_close(moved,x+fraction.unsqueeze(-1)*d)
            torch.testing.assert_close(moved[:,:,1,:],x.expand_as(d)[:,:,1,:])
        with self.assertRaises(ValueError):
            match(x,d,"invalid")
