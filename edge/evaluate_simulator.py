"""Run the frozen packed CNN on the entire held-out test split, with AP fusion."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from edge.model import EdgeStudent
from edge.train import Cached, metrics


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','quant','cache','toolchain','output']:
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Preserve frozen target evaluation')
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model=EdgeStudent(ck['config'].get('variant','tiny')).eval();model.load_state_dict(ck['model'])
    q=json.loads((args.quant/'report.json').read_text());ds=Cached(args.cache,'testing')
    ins,outs=q['input_scales'],q['output_scales']
    sys.path.insert(0,str(args.toolchain/'tools'))
    from tvalidator.thinker_runner import ThinkerRunner
    labels=[];predictions={k:[] for k in ['both','audio','video']}
    os.chdir(args.output)
    with (args.output/'simulator.log').open('w') as log,contextlib.redirect_stdout(log),torch.no_grad():
        for i in range(len(ds)):
            a,v,y,_=ds[i];visual=[]
            for frame in range(3):
                integers=[np.ascontiguousarray(np.clip(np.floor(x*s+.5),-128,127),dtype=np.int8)
                          for x,s in zip([a[None].numpy(),v[frame:frame+1].numpy()],ins)]
                # This upstream Python wrapper creates a new executor on every
                # run; pair each run with finalize, rather than accumulating plans.
                runner=ThinkerRunner(str(args.toolchain/'bin/libthinker.so'),'venus')
                assert runner.load_model(thinker_res_path=str(args.quant/'encoders.bin'))
                runner.run(integers);out=[np.array(x,copy=True) for x in runner.get_output()]
                memory=dict(psram=runner.use_psram_size,share=runner.use_share_size)
                runner.finalize()
                if frame==0:aa=out[0].astype(np.float32).reshape(1,64,10).transpose(0,2,1)/outs[0]
                visual.append(out[1].astype(np.float32).reshape(1,64)/outs[1])
            vv=np.stack(visual,1)
            for mode,mask in [('both',(1,1)),('audio',(1,0)),('video',(0,1))]:
                logits=model.fusion(torch.from_numpy(aa.copy()),torch.from_numpy(vv),torch.tensor([mask]))
                if not torch.isfinite(logits).all():raise RuntimeError('Nonfinite AP output')
                predictions[mode].append(int(logits.argmax()))
            labels.append(y)
    result=dict(subset='testing',backend='Thinker VENUS C simulator CNN + FP32 AP attention',board_verified=False,
                model_sha256=hashlib.sha256((args.quant/'encoders.bin').read_bytes()).hexdigest(),
                results={mode:metrics(labels,pred) for mode,pred in predictions.items()},memory=memory,
                clips=[dict(id=ds.meta['rows'][idx]['id'],label=labels[i],
                            predictions={mode:p[i] for mode,p in predictions.items()}) for i,idx in enumerate(ds.ids)])
    (args.output/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v['accuracy'] for k,v in result['results'].items()},indent=2))


if __name__=='__main__':main()
