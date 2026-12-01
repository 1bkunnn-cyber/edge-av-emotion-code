"""Frozen quantized CNN + FP32 AP attention evaluation; no training or calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from edge.model import EdgeStudent
from edge.quantize import restore_quantized, as_float
from edge.train import Cached, metrics


@torch.no_grad()
def evaluate(model: EdgeStudent, cache: Path, subset: str) -> dict:
    predictions={mode:[] for mode in ['both','audio','video']}; labels=[]
    for a,v,y,_ in torch.utils.data.DataLoader(Cached(cache,subset),batch_size=8):
        n,t=v.shape[:2]
        aa=as_float(model.encoders.audio(a)).squeeze(2).transpose(1,2)
        vv=as_float(model.encoders.face(v.reshape(n*t,3,v.shape[-2],v.shape[-1]))).reshape(n,t,64)
        for mode in predictions:
            valid=torch.ones(n,2)
            if mode=='audio': valid[:,1]=0
            if mode=='video': valid[:,0]=0
            logits=model.fusion(aa,vv,valid)
            if not torch.isfinite(logits).all(): raise RuntimeError('Nonfinite logits')
            predictions[mode].extend(logits.argmax(1).tolist())
        labels.extend(y.tolist())
    return {k:metrics(labels,v) for k,v in predictions.items()}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','quant','cache','output']:
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve frozen test')
    torch.set_num_threads(2)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model=EdgeStudent(ck['config'].get('variant','tiny')).eval();model.load_state_dict(ck['model'])
    model.encoders=restore_quantized(model.encoders,args.quant,args.cache)
    val=evaluate(model,args.cache,'validation')
    saved=json.loads((args.quant/'report.json').read_text())['quantized_validation']['accuracy']
    assert abs(val['both']['accuracy']-saved)<1e-10,'Restored checkpoint changed validation predictions'
    result=dict(validation=val,testing=evaluate(model,args.cache,'testing'),board_verified=False,
                cnn='Linger calibrated int8',fusion='FP32 AP equivalent',missing_modalities='feature masks; not retrained unimodal models',
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                resource_sha256=hashlib.sha256((args.quant/'encoders.bin').read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:{m:r['accuracy'] for m,r in v.items()} for k,v in result.items() if k in ['validation','testing']},indent=2))


if __name__=='__main__':main()
