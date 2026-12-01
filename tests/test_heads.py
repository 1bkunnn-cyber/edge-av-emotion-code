"""Check head math and fusion limits, not accuracy on toy data."""
import unittest
import numpy as np
import torch
from improve.independent_heads import IndependentHead, mixture, temporal_features
from improve.learned_fusion import LearnedFusion


class IndependentHeadTests(unittest.TestCase):
    def test_population_temporal_statistics(self):
        x = torch.stack((torch.zeros(2,64), torch.full((2,64), 2.)), 1)
        torch.testing.assert_close(temporal_features(x, True), torch.ones(2,128))

    def test_training_normalization_frozen_and_constant_channel_finite(self):
        head = IndependentHead('stats_linear', torch.zeros(4,10,64))
        center = head.center.clone(); scale = head.scale.clone()
        self.assertTrue(torch.isfinite(head(torch.ones(2,10,64))).all())
        torch.testing.assert_close(head.center, center); torch.testing.assert_close(head.scale, scale)

    def test_mixture_endpoints_and_normalization(self):
        joint = np.eye(8, dtype=np.float32)
        audio = np.roll(joint, 1, axis=1); video = np.roll(joint, 2, axis=1)
        np.testing.assert_array_equal(mixture(joint,audio,video,1,.3),joint)
        np.testing.assert_array_equal(mixture(joint,audio,video,0,1),audio)
        np.testing.assert_array_equal(mixture(joint,audio,video,0,0),video)
        np.testing.assert_allclose(mixture(joint,audio,video,.75,.25).sum(1),1.)
        with self.assertRaises(ValueError):mixture(joint,audio,video,-1,.5)

    def test_head_save_reload(self):
        train=torch.randn(4,10,64)
        for family in ('mean_linear','stats_linear','stats_mlp'):
            first=IndependentHead(family,train);second=IndependentHead(family,train*100)
            second.load_state_dict(first.state_dict(),strict=True)
            torch.testing.assert_close(first(train),second(train))

    def test_nonfinite_features_rejected(self):
        with self.assertRaises(ValueError):temporal_features(torch.full((2,10,64),float('nan')),True)

    def test_fusion_gradients_reach_both_modalities_and_gate(self):
        for representation in ('stats','flatten'):
            for family in ('concat','bilinear16','crossgate16'):
                a=torch.randn(4,10,64,requires_grad=True);v=torch.randn(4,3,64,requires_grad=True)
                model=LearnedFusion(family,a.detach(),v.detach(),representation).eval()
                joint=model(a,v)[0]
                self.assertEqual(joint.shape,(4,8));joint.square().sum().backward()
                for value in (a.grad,v.grad):
                    self.assertTrue(torch.isfinite(value).all());self.assertGreater(float(value.abs().sum()),0)
                if family=='crossgate16':
                    for layer in (model.ag,model.vg):
                        self.assertGreater(float(layer.weight.grad.abs().sum()),0)

    def test_flatten_retains_order_and_statistics_do_not(self):
        a=torch.randn(3,10,64);v=torch.randn(3,3,64)
        model=LearnedFusion('crossgate16',a,v,'flatten')
        self.assertFalse(torch.equal(model.encode(a),model.encode(a.flip(1))))
        torch.testing.assert_close(temporal_features(a,True),temporal_features(a.flip(1),True))


if __name__ == '__main__':unittest.main()
