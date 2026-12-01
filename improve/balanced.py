"""Same-capacity, trainable AV model and explicit OGM/PMR training mechanisms.

Resource-constrained adaptation; not a reproduction of the authors' ResNet18s.
PMR follows paper Eq6-13, including early strong-modality entropy regularization.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from improve.supervised import build_student


class MaskedConcat(nn.Module):
    def __init__(self) -> None:
        super().__init__();self.classifier=nn.Linear(128,8)

    def forward(self,a: torch.Tensor,v: torch.Tensor,valid: torch.Tensor) -> torch.Tensor:
        if a.ndim!=3 or v.ndim!=3 or a.shape[0]!=v.shape[0] or a.shape[-1]!=64 or v.shape[-1]!=64:
            raise ValueError('Expected audio/video tokens [B,T,64]')
        if valid.shape!=(len(a),2) or not torch.all((valid==0)|(valid==1)) or torch.any(valid.sum(1)==0):
            raise ValueError('One or both modalities must be valid')
        a=torch.where(valid[:,0,None,None].bool(),a,torch.zeros_like(a))
        v=torch.where(valid[:,1,None,None].bool(),v,torch.zeros_like(v))
        if not torch.isfinite(a).all() or not torch.isfinite(v).all():raise ValueError('Nonfinite valid input')
        return self.classifier(torch.cat((a.mean(1),v.mean(1)),1))

    def decompose(self,a: torch.Tensor,v: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
        w=self.classifier.weight;b=self.classifier.bias/2
        return F.linear(a.mean(1),w[:,:64],b),F.linear(v.mean(1),w[:,64:],b)


def build_balanced(config: dict) -> nn.Module:
    model=build_student(config);model.fusion=MaskedConcat()
    return model


@torch.no_grad()
def ogm_coefficients(a: torch.Tensor,v: torch.Tensor,y: torch.Tensor,alpha: float=.8) -> tuple[float,float]:
    if alpha<=0:raise ValueError('Positive OGM alpha required')
    pa=a.softmax(1).gather(1,y[:,None]).sum().clamp_min(1e-12)
    pv=v.softmax(1).gather(1,y[:,None]).sum().clamp_min(1e-12)
    ratio=float(pa/pv)
    if ratio>1:return float(1-torch.tanh(torch.tensor(alpha*ratio))),1.
    if ratio<1:return 1.,float(1-torch.tanh(torch.tensor(alpha/ratio)))
    return 1.,1.


@torch.no_grad()
def modulate_convolutions(module: nn.Module,coefficient: float,noise: bool,
                          generator: torch.Generator) -> None:
    if not 0<=coefficient<=1:raise ValueError('Invalid OGM coefficient')
    for p in module.parameters():
        if p.grad is None or p.grad.ndim!=4:continue
        sigma=p.grad.std()+1e-8
        p.grad.mul_(coefficient)
        if noise:p.grad.add_(torch.randn(p.grad.shape,device=p.device,dtype=p.dtype,generator=generator)*sigma)


@torch.no_grad()
def prototypes(x: torch.Tensor,y: torch.Tensor,classes: int=8,old: torch.Tensor|None=None,
               momentum: float=.8) -> torch.Tensor:
    if x.ndim!=2 or y.shape!=(len(x),) or not torch.isfinite(x).all() or torch.any((y<0)|(y>=classes)):
        raise ValueError('Invalid prototype input')
    counts=torch.bincount(y,minlength=classes)
    if torch.any(counts==0):raise ValueError('Prototype subset must cover every class')
    result=torch.stack([x[y==c].mean(0) for c in range(classes)]).detach()
    if old is not None:
        if old.shape!=result.shape or not 0<=momentum<1 or not torch.isfinite(old).all():
            raise ValueError('Invalid prototype momentum state')
        result=old*momentum+result*(1-momentum)
    return result


def prototype_logits(x: torch.Tensor,p: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(x).all() or not torch.isfinite(p).all():raise ValueError('Nonfinite prototype features')
    return -(x[:,None,:]-p.detach()[None,:,:]).square().sum(-1).clamp_min(1e-12).sqrt()


def pmr_terms(a: torch.Tensor,v: torch.Tensor,y: torch.Tensor,pa: torch.Tensor,pv: torch.Tensor,
              *,alpha: float=1.,mu: float=.01,early: bool=True) -> tuple[torch.Tensor,dict]:
    la=prototype_logits(a,pa);lv=prototype_logits(v,pv)
    with torch.no_grad():
        sa=la.softmax(1).gather(1,y[:,None]).sum().clamp_min(1e-12)
        sv=lv.softmax(1).gather(1,y[:,None]).sum().clamp_min(1e-12)
        rho=float(sa/sv)
        beta=min(1.,max(0.,1/rho-1)) if rho<1 else 0.
        gamma=min(1.,max(0.,rho-1)) if rho>1 else 0.
    pce=alpha*(beta*F.cross_entropy(la,y)+gamma*F.cross_entropy(lv,y))
    entropy=lambda z:-(z.softmax(1)*z.log_softmax(1)).sum(1).mean()
    # Opposite coefficients: PCE accelerates the weak branch; PER restrains the strong one.
    per=mu*(gamma*entropy(la)+beta*entropy(lv)) if early else la.sum()*0+lv.sum()*0
    loss=pce-per
    return loss,dict(ratio_audio_video=rho,beta_audio=beta,gamma_video=gamma,
        pce=float(pce.detach()),entropy_penalty=float(per.detach()))
