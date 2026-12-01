import unittest
import torch
from improve.independent_heads import temporal_features


class SafeStatisticsTests(unittest.TestCase):
    def test_zero_variance_forward_exact_and_gradient_finite(self):
        x=torch.zeros(2,10,64,requires_grad=True)
        out=temporal_features(x,True)
        self.assertTrue(torch.equal(out,torch.zeros(2,128)))
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(x.grad,torch.full_like(x,.1))
        torch.manual_seed(8);y=torch.randn(3,10,64,requires_grad=True);y.data[:,:,0]=2
        mean=y.mean(1);ref=torch.cat((mean,((y-mean[:,None])**2).mean(1).sqrt()),1)
        actual=temporal_features(y,True)
        self.assertTrue(torch.equal(actual,ref))
        actual.sum().backward();self.assertTrue(torch.isfinite(y.grad).all())


if __name__=='__main__':unittest.main()
