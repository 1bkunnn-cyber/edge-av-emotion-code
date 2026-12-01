import unittest
import torch
from torch import nn
from improve.balanced import MaskedConcat, ogm_coefficients, modulate_convolutions, prototypes, pmr_terms

class BalancedTests(unittest.TestCase):
    def test_concat_decomposition_and_single_route_isolation(self):
        torch.manual_seed(1);model=MaskedConcat();a=torch.randn(3,10,64,requires_grad=True);v=torch.randn(3,3,64,requires_grad=True)
        both=torch.ones(3,2);full=model(a,v,both);aa,vv=model.decompose(a,v)
        torch.testing.assert_close(full,aa+vv)
        bad=torch.full_like(v,float('nan'))
        out=model(a,bad,torch.tensor([[1.,0.]]).expand(3,-1))
        torch.testing.assert_close(out,model(a,v*999,torch.tensor([[1.,0.]]).expand(3,-1)))
        self.assertTrue(torch.isfinite(out).all())
        full.sum().backward();self.assertGreater(float(a.grad.abs().sum()),0);self.assertGreater(float(v.grad.abs().sum()),0)
        with self.assertRaises(ValueError):model(a,v,torch.zeros(3,2))
        with self.assertRaises(ValueError):model(a,bad,both)
        with self.assertRaises(ValueError):model(a,v,torch.full((3,2),2.))

    def test_ogm_strength_and_scope(self):
        y=torch.tensor([0,0]);strong=torch.tensor([[5.,0.],[5.,0.]]);weak=torch.zeros(2,2)
        ca,cv=ogm_coefficients(strong,weak,y,.8);self.assertLess(ca,1);self.assertEqual(cv,1)
        self.assertEqual(ogm_coefficients(weak,weak,y,.8),(1.,1.))
        module=nn.Sequential(nn.Conv2d(1,2,3),nn.Flatten(),nn.Linear(2,2))
        for p in module.parameters():p.grad=torch.ones_like(p)
        modulate_convolutions(module,.25,False,torch.Generator().manual_seed(1))
        torch.testing.assert_close(module[0].weight.grad,torch.full_like(module[0].weight,.25))
        torch.testing.assert_close(module[0].bias.grad,torch.ones_like(module[0].bias))
        torch.testing.assert_close(module[2].weight.grad,torch.ones_like(module[2].weight))

    def test_prototype_centroids_and_momentum(self):
        x=torch.tensor([[0.,2.],[2.,4.],[8.,6.],[10.,8.]])
        y=torch.tensor([0,0,1,1]);p=prototypes(x,y,2)
        torch.testing.assert_close(p,torch.tensor([[1.,3.],[9.,7.]]));self.assertFalse(p.requires_grad)
        torch.testing.assert_close(prototypes(x,y,2,torch.zeros_like(p),.8),p*.2)
        with self.assertRaises(ValueError):prototypes(x,y,3)

    def test_pmr_has_weak_pce_and_early_strong_entropy(self):
        y=torch.tensor([0,1]);p=torch.tensor([[0.,0.],[2.,2.]])
        a=torch.tensor([[1.1,1.1],[.9,.9]],requires_grad=True)
        v=torch.tensor([[.1,.1],[1.9,1.9]],requires_grad=True)
        early,info=pmr_terms(a,v,y,p,p,alpha=1.,mu=.01,early=True)
        late,last=pmr_terms(a,v,y,p,p,alpha=1.,mu=.01,early=False)
        self.assertGreater(info['beta_audio'],0);self.assertEqual(info['gamma_video'],0)
        self.assertGreater(info['entropy_penalty'],0);self.assertEqual(last['entropy_penalty'],0)
        self.assertLess(float(early.detach()),float(late.detach()))
        early.backward();self.assertTrue(torch.isfinite(a.grad).all());self.assertGreater(float(a.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(v.grad).all());self.assertGreater(float(v.grad.abs().sum()),0)

if __name__=='__main__':unittest.main()
