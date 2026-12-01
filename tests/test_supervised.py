"""Safety and gradient geometry for direct, teacher-free joint training."""
import importlib.util
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch


class SupervisedTests(unittest.TestCase):
    def implementation(self):
        self.assertIsNotNone(importlib.util.find_spec('improve.supervised'), 'Teacher-free training implementation missing')
        from improve import supervised
        return supervised

    def test_conflict_integration_is_common_descent_and_finite(self):
        module=self.implementation()
        primary=[torch.tensor([1.,0.])];auxiliary=[torch.tensor([-1.,1.])]
        combined,meta=module.integrate_gradients(primary,auxiliary)
        self.assertLess(meta['cosine'],0.)
        self.assertGreaterEqual(float((combined[0]*primary[0]).sum()),-1e-7)
        self.assertGreaterEqual(float((combined[0]*auxiliary[0]).sum()),-1e-7)
        self.assertTrue(torch.isfinite(combined[0]).all())

    def test_zero_opposite_and_nonfinite_gradients_handled(self):
        module=self.implementation()
        for first,second in (([0.,0.],[0.,0.]),([1.,0.],[-1.,0.]),([0.,0.],[1.,2.])):
            gradients,_=module.integrate_gradients([torch.tensor(first)],[torch.tensor(second)])
            self.assertTrue(torch.isfinite(gradients[0]).all())
        with self.assertRaises(ValueError):module.integrate_gradients([torch.tensor([float('nan')])],[torch.ones(1)])

    def test_direct_cache_never_opens_teacher_and_test_split_is_locked(self):
        module=self.implementation()
        import json
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            rows=[dict(id=f'01-01-01-01-01-01-{a:02d}',subset=s,label=0) for a,s in ((1,'training'),(11,'validation'),(5,'testing'))]
            (root/'index.json').write_text(json.dumps(dict(rows=rows,visual_normalization='zero_one')))
            np.save(root/'audio.npy',np.zeros((3,1,10,160),np.float32));np.save(root/'faces.npy',np.full((3,3,3,112,112),255,np.uint8))
            dataset=module.DirectCache(root,'training')
            self.assertEqual(len(dataset),1)
            a,v,y=dataset[0];self.assertEqual(float(v.min()),1.)
            self.assertEqual(a.shape,(1,10,160));self.assertEqual(y,0)
            with self.assertRaises(ValueError):module.DirectCache(root,'testing')
            dataset.close()

    def test_auxiliary_gradient_updates_both_encoders_and_export_has_no_aux(self):
        module=self.implementation()
        from edge.model import EdgeStudent
        torch.set_num_threads(2);torch.manual_seed(7)
        student=EdgeStudent('tiny');aux=module.AuxiliaryHeads()
        a=torch.randn(2,1,10,160);v=torch.rand(2,3,3,64,64);y=torch.tensor([1,2])
        losses=module.objectives(student,aux,a,v,y)
        self.assertEqual(set(losses),{'both','audio','video'})
        stats=module.backward_objectives(student,losses,'conflict')
        for branch in (student.encoders.audio,student.encoders.face):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters() if p.grad is not None),0)
        self.assertIn('audio',stats);self.assertIn('video',stats)
        exported=module.student_checkpoint(student,dict(variant='tiny'),0,{})
        fresh=EdgeStudent('tiny');fresh.load_state_dict(exported['model'],strict=True)
        self.assertFalse(any('aux' in k for k in exported['model']))

    def test_audio_widening_preserves_function_and_breaks_weight_symmetry(self):
        module=self.implementation()
        self.assertTrue(hasattr(module,'widen_audio'),'Function-preserving audio widening missing')
        from edge.model import EdgeStudent
        torch.set_num_threads(2);torch.manual_seed(7)
        student=EdgeStudent('tiny').eval();original=student.encoders.audio
        widened=module.widen_audio(original).eval();x=torch.randn(3,1,10,160)
        with torch.no_grad():torch.testing.assert_close(original(x),widened(x),atol=1e-5,rtol=1e-4)
        self.assertEqual(sum(p.numel() for p in widened.parameters()),23072)
        self.assertFalse(torch.equal(widened[2].weight[:,:32],widened[2].weight[:,32:]))
        student.encoders.audio=widened
        exported=module.student_checkpoint(student,dict(variant='tiny',audio_width='wide32_64'),0,{})
        restored=module.build_student(exported['config']);restored.load_state_dict(exported['model'],strict=True)

    def test_relearn_initialization_retains_only_visual_weights(self):
        self.assertIsNotNone(importlib.util.find_spec('improve.relearn_audio'),'Audio relearning implementation missing')
        from improve.relearn_audio import initialize
        from edge.model import EdgeStudent
        torch.manual_seed(17);old=EdgeStudent('tiny')
        checkpoint=dict(model=old.state_dict(),config=dict(variant='tiny'))
        new=initialize(checkpoint)
        for key,value in old.encoders.face.state_dict().items():
            self.assertTrue(torch.equal(value,new.encoders.face.state_dict()[key]))
        self.assertTrue(all(not p.requires_grad for p in new.encoders.face.parameters()))
        self.assertFalse(torch.equal(old.fusion.classifier[0].weight,new.fusion.classifier[0].weight))


if __name__=='__main__':unittest.main()
