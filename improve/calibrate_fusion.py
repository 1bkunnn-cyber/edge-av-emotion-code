"""Fit train-only channel corrections and fold them exactly into the existing AP ABI."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from edge.model import CrossAttention, EdgeStudent
from improve.data import SIMULATOR, Tokens, new_directory, sha256, write_json
from improve.evaluation import evaluate_fusion, selection_key


def affine_fit(quant: np.ndarray, reference: np.ndarray, ridge: float, bias_only: bool = False) -> tuple[np.ndarray,np.ndarray]:
    if quant.shape!=reference.shape or quant.shape[-1]!=64 or ridge<0:
        raise ValueError('Mismatched channel calibration arrays')
    x=quant.astype(np.float64).reshape(-1,64);y=reference.astype(np.float64).reshape(-1,64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite calibration features')
    mx,my=x.mean(0),y.mean(0)
    var=((x-mx)**2).mean(0);cov=((x-mx)*(y-my)).mean(0)
    slopes=np.ones(64) if bias_only else np.divide(cov+ridge*var,(1+ridge)*var,out=np.ones(64),where=var>1e-10)
    slopes=np.clip(slopes,.25,4.)
    return slopes.astype(np.float32),(my-slopes*mx).astype(np.float32)


def fold_correction(original: CrossAttention, audio_scale: np.ndarray, audio_bias: np.ndarray,
                    video_scale: np.ndarray, video_bias: np.ndarray) -> CrossAttention:
    vectors=[torch.as_tensor(x,dtype=torch.float32) for x in (audio_scale,audio_bias,video_scale,video_bias)]
    if any(x.shape!=(64,) or not torch.isfinite(x).all() for x in vectors):raise ValueError('Invalid correction')
    sa,ba,sv,bv=vectors
    if torch.any(sa<=0) or torch.any(sv<=0):raise ValueError('Positive channel scales required')
    model=copy.deepcopy(original).cpu().eval()
    with torch.no_grad():
        model.audio_position.copy_((model.audio_position+ba)/sa)
        model.video_position.copy_((model.video_position+bv)/sv)
        for name in ('aq','ak','av'):getattr(model,name).weight.mul_(sa[None])
        for name in ('vq','vk','vv'):getattr(model,name).weight.mul_(sv[None])
        model.classifier[0].weight[:,:64].mul_(sa[None])
        model.classifier[0].weight[:,64:128].mul_(sv[None])
    return model


def paired(train: Tokens,fp: Tokens) -> None:
    if train.rows!=fp.rows:raise ValueError('Quant/FP32 IDs, order or labels differ')
    a,b=train.manifest['provenance'],fp.manifest['provenance']
    if a['backend']!=SIMULATOR or b['backend']!='pytorch_fp32':raise ValueError('Real simulator and FP32 tokens required')
    if a['checkpoint_sha256']!=b['checkpoint_sha256']:raise ValueError('Paired checkpoint mismatch')
    if any(r['subset']=='testing' for r in train.manifest['rows']+fp.manifest['rows']):
        raise ValueError('Calibration experiment excludes testing tokens')


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('quant-tokens','fp32-tokens','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    qt=Tokens(args.quant_tokens,'training');qv=Tokens(args.quant_tokens,'validation')
    ft=Tokens(args.fp32_tokens,'training');paired(qt,ft)
    if sha256(args.checkpoint)!=qt.manifest['provenance']['checkpoint_sha256']:raise ValueError('Wrong baseline')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    student=EdgeStudent(ck['config'].get('variant','tiny'));student.load_state_dict(ck['model'],strict=True)
    original=copy.deepcopy(student.fusion).eval()
    output=new_directory(args.output)
    initial=evaluate_fusion(original,qv);best=selection_key(initial);weights=copy.deepcopy(original.state_dict())
    trials=[];chosen=None
    xa,xv=qt.audio[qt.indices],qt.video[qt.indices];ya,yv=ft.audio[ft.indices],ft.video[ft.indices]
    for method,ridge in [('bias',0.),('affine',0.),('affine',.1),('affine',1.),('affine',10.)]:
        sa,ba=affine_fit(xa,ya,ridge,method=='bias');sv,bv=affine_fit(xv,yv,ridge,method=='bias')
        for strength in (.25,.5,1.):
            a=1+strength*(sa-1);b=strength*ba;v=1+strength*(sv-1);w=strength*bv
            model=fold_correction(original,a,b,v,w)
            report=evaluate_fusion(model,qv);key=selection_key(report)
            params=dict(method=method,ridge=ridge,strength=strength,audio_scale=a.tolist(),audio_bias=b.tolist(),video_scale=v.tolist(),video_bias=w.tolist())
            row=dict(**params,results=report['results'],fusion_effect=report['fusion_effect'])
            trials.append(row)
            print('CALIBRATION_TRIAL',method,ridge,strength,key,flush=True)
            # Preserve accuracy as well as the primary Macro-F1 when promoting.
            if key>best and report['results']['both']['accuracy']>=initial['results']['both']['accuracy']:
                best=key;chosen=params;weights=copy.deepcopy(model.state_dict())
    student.fusion.load_state_dict(weights,strict=True)
    selected=evaluate_fusion(student.fusion,qv)
    metadata=dict(schema=1,baseline_checkpoint_sha256=sha256(args.checkpoint),
       encoder_sha256=qt.manifest['provenance']['encoder_sha256'],token_manifest_sha256=sha256(args.quant_tokens/'manifest.json'),
       fp32_manifest_sha256=sha256(args.fp32_tokens/'manifest.json'),selected_epoch=0,
       selection='Training-only channel regression; validation both Macro-F1 then accuracy; no accuracy decline',
       testing_accessed=False,synthetic_smoke=False,cnn_weights_unchanged=True,board_verified=False,
       improved_over_baseline=chosen is not None,calibration=chosen,
       source_sha256={f.name:sha256(f) for f in Path(__file__).parent.glob('*.py')})
    state={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
    for name,value in ck['model'].items():
        if name.startswith('encoders.') and not torch.equal(value.cpu(),state[name]):raise RuntimeError('Frozen encoder changed')
    torch.save(dict(model=state,config=ck['config'],epoch=0,accuracy_adaptation=metadata),output/'best.pth')
    write_json(output/'baseline-validation.json',initial)
    write_json(output/'selected-validation.json',selected)
    write_json(output/'trials.json',trials)
    write_json(output/'report.json',dict(**metadata,stage='complete',baseline=initial['results'],selected=selected['results'],
               checkpoint_sha256=sha256(output/'best.pth'),deterministic_fit=True,trial_count=len(trials)))
    print('CHANNEL_CALIBRATION_COMPLETE',bool(chosen),selected['results']['both']['accuracy'],selected['results']['both']['macro_f1'])


if __name__=='__main__':main()
