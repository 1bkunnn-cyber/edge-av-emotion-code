"""E0 paired FP32/int8 tokens and predictions, with identical validation IDs."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from improve.data import SIMULATOR, Tokens, new_directory, sha256, write_json
from improve.evaluate import load_fusion
from improve.evaluation import evaluate_fusion


def compare_arrays(reference: np.ndarray, actual: np.ndarray) -> dict:
    error=actual.astype(np.float64)-reference.astype(np.float64)
    norm=float(np.linalg.norm(reference.astype(np.float64)))
    return dict(max_abs=float(np.abs(error).max()),rmse=float(np.sqrt(np.mean(error**2))),
                relative_l2=None if norm==0 else float(np.linalg.norm(error)/norm))


def compare(fp: Tokens, quant: Tokens, checkpoint: Path) -> dict:
    if fp.subset!='validation' or quant.subset!='validation':
        raise ValueError('Backend diagnosis uses validation, not the old test')
    if fp.rows!=quant.rows:
        raise ValueError('Backend IDs, labels, order or splits differ')
    p,q=fp.manifest['provenance'],quant.manifest['provenance']
    if p['backend']!='pytorch_fp32' or q['backend']!=SIMULATOR:
        raise ValueError('Require FP32 versus C-simulator caches')
    if p['checkpoint_sha256']!=q['checkpoint_sha256']:
        raise ValueError('Backend checkpoints differ')
    model,_=load_fusion(checkpoint,fp)
    # The comparison uses the unadapted shared head for a controlled E0 contrast.
    if sha256(checkpoint)!=p['checkpoint_sha256']:
        raise ValueError('Use original baseline checkpoint for backend diagnosis')
    fr=evaluate_fusion(model.fusion,fp);qr=evaluate_fusion(model.fusion,quant)
    cases=[]
    for i,row in enumerate(fp.rows):
        ia,iq=fp.indices[i],quant.indices[i]
        cases.append(dict(id=row['id'],label=row['label'],
                          audio_error=compare_arrays(fp.audio[ia],quant.audio[iq]),
                          video_error=compare_arrays(fp.video[ia],quant.video[iq]),
                          fp32=fr['clips'][i],int8=qr['clips'][i]))
    effects={}
    for mode in ('both','audio','video'):
        a=np.array([x['predictions'][mode]==x['label'] for x in fr['clips']])
        b=np.array([x['predictions'][mode]==x['label'] for x in qr['clips']])
        effects[mode]=dict(fp32_correct_int8_wrong=int((a & ~b).sum()),
                           fp32_wrong_int8_correct=int((~a & b).sum()))
    return dict(fp32=fr['results'],int8=qr['results'],paired_effects=effects,clips=cases,
                board_verified=False,testing_accessed=False)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fp32','quant','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    result=compare(Tokens(args.fp32,'validation'),Tokens(args.quant,'validation'),args.checkpoint)
    output=new_directory(args.output);write_json(output/'report.json',result)
    print('BACKEND_COMPARISON_COMPLETE',result['paired_effects'])


if __name__=='__main__':main()
