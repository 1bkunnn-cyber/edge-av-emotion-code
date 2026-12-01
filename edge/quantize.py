"""Training-only calibration, CNN pack, and optional validation with AP fusion."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from edge.model import EdgeStudent
from edge.train import Cached, metrics
from edge.expand_groups import expand_graph


def fold(model: nn.Module) -> nn.Module:
    model = copy.deepcopy(model).eval()
    for parent in list(model.modules()):
        children = list(parent.named_children())
        for (an, a), (bn, b) in zip(children, children[1:]):
            if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                setattr(parent, an, fuse_conv_bn_eval(a, b)); setattr(parent, bn, nn.Identity())
    return model


def as_float(x: torch.Tensor) -> torch.Tensor:
    import linger
    return linger.from_qtensor_to_tensor(x) if isinstance(x, linger.QTensor) else x


def equalize_pool(model: nn.Module) -> list:
    """Stock VENUS power-of-two pooling must retain its input quantization scale."""
    from linger.quant.ops.qmodule.qavgpool2d import QAvgPool2d
    changed=[]
    for name, layer in model.named_modules():
        if isinstance(layer, QAvgPool2d):
            source=float(layer.input_quantizer.scale)
            layer.output_quantizer.scale.fill_(source)
            changed.append(dict(name=name,scale=source))
    return changed


def restore_quantized(model: nn.Module, quant_path: Path, cache: Path) -> nn.Module:
    """Materialize Linger's lazy Cat/Add quantizers before strict checkpoint restore."""
    import linger
    with linger.calibration(): q=linger.init(fold(model),config_file=str(quant_path/'venus.yaml'))
    a,v,_,_=Cached(cache,'training')[0]
    with torch.no_grad(),linger.calibration(q): q(a[None],v[:1])
    q.load_state_dict(torch.load(quant_path/'encoders-quant.pth',map_location='cpu',weights_only=False)['model'],strict=True)
    return q.eval()


@torch.no_grad()
def validate(model: EdgeStudent, dataset: Cached) -> dict:
    labels=[]; predictions=[]
    for a,v,y,_ in torch.utils.data.DataLoader(dataset,batch_size=16):
        # Encoders may be quantized; leave AP fusion FP32 and dequantize its inputs.
        aa=as_float(model.encoders.audio(a)).squeeze(2).transpose(1,2)
        n,t=v.shape[:2]
        vv=as_float(model.encoders.face(v.reshape(n*t,3,v.shape[-2],v.shape[-1]))).reshape(n,t,64)
        x=model.fusion(aa,vv,torch.ones(n,2))
        if not torch.isfinite(x).all(): raise RuntimeError('Nonfinite quantized logits: reject this conversion')
        labels.extend(y.tolist()); predictions.extend(x.argmax(1).tolist())
    return metrics(labels,predictions)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--toolchain',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--variant',choices=['tiny','efficient','efficient112'],default='tiny')
    args=p.parse_args()
    import linger
    import onnx
    from edge.repack_cat import normalize_concat
    if args.output.exists(): raise FileExistsError('Preserve previous conversion evidence')
    args.output.mkdir(parents=True)
    torch.set_num_threads(2); torch.manual_seed(7)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False) if args.checkpoint else None
    variant=checkpoint['config'].get('variant','tiny') if checkpoint else args.variant
    model=EdgeStudent(variant).eval()
    if args.checkpoint:
        model.load_state_dict(checkpoint['model'])
    train=Cached(args.cache,'training')
    # Up to 16 clips/class; no validation/test selection for calibration.
    selected=[]
    for label in range(8):
        selected.extend(i for i in range(len(train)) if train.meta['rows'][train.ids[i]]['label']==label)
    chosen=[]
    for label in range(8):
        ids=[i for i in selected if train.meta['rows'][train.ids[i]]['label']==label]
        chosen.extend(ids[int(i)] for i in np.linspace(0,len(ids)-1,min(16,len(ids))))
    a,v,_,_=train[chosen[0]]; example=(a[None],v[:1])
    reference=model.encoders(*example)
    folded=fold(model.encoders)
    for x,y in zip(reference,folded(*example)): torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-4)
    config=args.output/'venus.yaml'
    config.write_text('device: cpu\nplatform: venus\nquant_method: NATIVE\nopen_quant: true\nquant_info:\n  a_calibrate_name: abs_max\n  w_calibrate_name: abs_max\n  weight_bits: 8\n  activate_bits: 8\n  bias_bits: 32\nclamp_info:\n  clamp_activation_value: null\n')
    with linger.calibration(): quant=linger.init(folded,config_file=str(config))
    with torch.no_grad(),linger.calibration(quant):
        for i in chosen:
            a,v,_,_=train[i]
            for j in range(3): quant(a[None],v[j:j+1])
    quant.eval()
    # Calibration propagates placeholder QTensor scales; one inference pass
    # refreshes each downstream input quantizer before fixing pool scales.
    with torch.no_grad(): quant(*example)
    pools=equalize_pool(quant)
    for name,value in quant.state_dict().items():
        if value.dtype.is_floating_point and not torch.isfinite(value).all():
            raise RuntimeError('Nonfinite calibrated state: '+name)
    with torch.no_grad():
        linger.onnx.export(quant,example,str(args.output/'encoders-int8.onnx'),opset_version=12,
                           input_names=['audio','face'],output_names=['audio_tokens','face_token'])
    torch.save(dict(model=quant.state_dict(),calibration_indices=[train.ids[i] for i in chosen]),args.output/'encoders-quant.pth')
    graph=onnx.load(str(args.output/'encoders-int8.onnx'))
    dense_changes=expand_graph(graph)
    cat_changes=normalize_concat(graph)
    onnx.save(graph,str(args.output/'encoders-int8.onnx'))
    attr=lambda n:{a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
    ins=[]; outs=[]
    for name in ['audio','face']:
        n=next(n for n in graph.graph.node if n.op_type=='Quant' and name in n.input)
        ins.append(float(attr(n)['scale_x']))
    for name in ['audio_tokens','face_token']:
        n=next(n for n in graph.graph.node if n.op_type=='Dequant' and name in n.output)
        outs.append(float(attr(n)['scale_o']))
    report=dict(random_weights=args.checkpoint is None,variant=variant,board_ready=False,calibration_training_only=True,
                equivalent_group_expansions=dense_changes,
                concat_requant_identity_convolutions=cat_changes,weight_split_limit=29696,
                calibration_indices=[train.ids[i] for i in chosen],pool_scales=pools,
                input_scales=ins,output_scales=outs,checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None)
    if args.checkpoint:
        validation=Cached(args.cache,'validation')
        report['fp32_validation']=validate(model,validation)
        model.encoders=quant
        report['quantized_validation']=validate(model,validation)
    env={**os.environ,'PYTHONPATH':str(args.toolchain/'tools')}
    cmd=[sys.executable,'-m','tpacker.tpacker','-g',str(args.output/'encoders-int8.onnx'),
         '-o',str(args.output/'encoders.bin'),'-p','venus','-r','393216','--psramsize','6291456',
         '--threshold1','29696','--threshold2','65536','--threshold3','65536','--threshold4','32768','-d','False']
    with (args.output/'pack.log').open('w') as log:
        packed=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    report.update(pack_returncode=packed.returncode,resource_bytes=(args.output/'encoders.bin').stat().st_size if (args.output/'encoders.bin').exists() else None)
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if packed.returncode: raise SystemExit(packed.returncode)


if __name__=='__main__': main()
