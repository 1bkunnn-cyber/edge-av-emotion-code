import unittest
import torch
from torch import nn
from improve.stats_blend import StatsBlend,fold_linear
from improve.independent_heads import IndependentHead


class DummyAttention(nn.Module):
    def forward(self,a,v,valid):
        return (a.mean(1)*valid[:,0:1]+v.mean(1)*valid[:,1:2])[:,:8]+valid[:,0:1]


class StatsBlendTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.a=torch.randn(4,10,64);self.v=torch.randn(4,3,64)
        self.ah=IndependentHead('stats_linear',self.a)
        self.vh=IndependentHead('stats_linear',self.v)
        self.model=StatsBlend(DummyAttention(),self.ah,self.vh).eval()

    def test_exact_mixture_and_single_fallback(self):
        mask=torch.ones(4,2)
        expected=.75*DummyAttention()(self.a,self.v,mask).softmax(1)+.125*(self.ah(self.a).softmax(1)+self.vh(self.v).softmax(1))
        torch.testing.assert_close(self.model(self.a,self.v,mask).softmax(1),expected)
        for row in ((1,0),(0,1)):
            mask=torch.tensor(row).expand(4,-1)
            torch.testing.assert_close(self.model(self.a,self.v,mask),DummyAttention()(self.a,self.v,mask),rtol=0,atol=0)

    def test_training_normalization_folds(self):
        weight,bias=fold_linear(self.ah)
        mean=self.a.mean(1);std=((self.a-mean[:,None])**2).mean(1).sqrt()
        actual=torch.cat((mean,std),1)@weight.T+bias
        # Folding changes the order of float32 multiply/add operations.
        torch.testing.assert_close(actual,self.ah(self.a),atol=3e-6,rtol=3e-6)
        precise=self.ah.double();data=self.a.double()
        weight,bias=fold_linear(precise)
        mean=data.mean(1);std=((data-mean[:,None])**2).mean(1).sqrt()
        torch.testing.assert_close(torch.cat((mean,std),1)@weight.T+bias,precise(data),atol=1e-12,rtol=1e-12)

    def test_refuse_invalid_and_nonfinite(self):
        for mask in (torch.zeros(4,2),torch.full((4,2),.5)):
            with self.assertRaises(ValueError):self.model(self.a,self.v,mask)
        bad=self.a.clone();bad[0,0,0]=float('nan')
        with self.assertRaises(ValueError):self.model(bad,self.v,torch.ones(4,2))


if __name__=='__main__':unittest.main()
