"""Check real model gradients, StatsBlend tests and integer arithmetic without user data."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    subprocess.run([sys.executable,'-B','scripts/verify_int8_pruning.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,check=True)
    import torch
    from improve.supervised import build_student
    from improve.independent_heads import IndependentHead
    from improve.stats_blend import StatsBlend
    torch.manual_seed(7);torch.set_num_threads(2)
    model=build_student({'variant':'efficient112','audio_width':'wide32_64'}).eval()
    audio=torch.randn(2,1,10,160).clamp(-1,1)
    faces=torch.rand(2,3,3,112,112)
    a,v=model.features(audio,faces)
    assert a.shape==(2,10,64) and v.shape==(2,3,64)
    head=StatsBlend(model.fusion,IndependentHead('stats_linear',a.detach()),
                    IndependentHead('stats_linear',v.detach()))
    loss=torch.nn.functional.cross_entropy(head(a,v,torch.ones(2,2)),torch.tensor([0,1]))
    loss.backward()
    grad=model.encoders.audio[0][0].weight.grad
    assert torch.isfinite(loss) and grad is not None and torch.isfinite(grad).all() and grad.abs().max()>0
    print('PASS: Efficient112 + wide audio + real StatsBlend forward/backward on synthetic input')
    print('SOURCE CHECKS PASSED. Synthetic checks do not reproduce dataset accuracy or board latency.')

if __name__=='__main__':main()
