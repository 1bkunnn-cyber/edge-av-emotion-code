"""Fixed v38 probability mixture with independent training-normalized linear heads."""
from __future__ import annotations
import torch
from torch import nn
from improve.independent_heads import IndependentHead


def fold_linear(head: IndependentHead) -> tuple[torch.Tensor,torch.Tensor]:
    if head.family!='stats_linear' or not isinstance(head.network,nn.Linear):
        raise ValueError('Expected a statistics linear head')
    if not torch.isfinite(head.center).all() or not torch.isfinite(head.scale).all() or torch.any(head.scale<=0):
        raise ValueError('Invalid frozen normalization')
    weight=head.network.weight.detach()/head.scale
    bias=head.network.bias.detach()-weight@head.center
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():raise ValueError('Nonfinite folded weights')
    return weight.clone(),bias.clone()


class StatsBlend(nn.Module):
    def __init__(self,attention: nn.Module,audio_head: IndependentHead,video_head: IndependentHead):
        super().__init__();self.attention=attention;self.audio_head=audio_head;self.video_head=video_head

    def forward(self,a: torch.Tensor,v: torch.Tensor,valid: torch.Tensor) -> torch.Tensor:
        if valid.shape!=(len(a),2) or not torch.all((valid==0)|(valid==1)) or torch.any(valid.sum(1)==0):
            raise ValueError('Require at least one binary valid modality')
        ma=valid[:,0,None,None].bool();mv=valid[:,1,None,None].bool()
        a=torch.where(ma,a,torch.zeros_like(a));v=torch.where(mv,v,torch.zeros_like(v))
        if not torch.isfinite(a).all() or not torch.isfinite(v).all():raise ValueError('Nonfinite valid features')
        baseline=self.attention(a,v,valid)
        both=valid.sum(1)==2
        if not torch.any(both):return baseline
        probability=.75*baseline[both].softmax(1)+.125*(self.audio_head(a[both]).softmax(1)+self.video_head(v[both]).softmax(1))
        output=baseline.clone();output[both]=probability.clamp_min(torch.finfo(probability.dtype).tiny).log()
        return output
