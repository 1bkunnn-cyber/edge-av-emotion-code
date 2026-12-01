"""Preserve calibrated arithmetic while avoiding VENUS's PSRAM concat requant path."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnx
from onnx import numpy_helper, helper


def normalize_concat(graph) -> list:
    producers={out:n for n in graph.graph.node for out in n.output}
    initializers={x.name:x for x in graph.graph.initializer}
    def channels(tensor: str) -> int:
        node=producers[tensor]
        if node.op_type=='QConv2d': return int(numpy_helper.to_array(initializers[node.input[1]]).shape[0])
        return channels(node.input[-1] if node.op_type=='QCat' else node.input[0])
    nodes=[];changes=[]
    for node in graph.graph.node:
        if node.op_type=='QCat':
            attrs={a.name:helper.get_attribute_value(a) for a in node.attribute}
            co=channels(node.input[-1]);target=float(attrs['scale_o'])
            assert attrs['o_bits']==8 and len(node.input)==2
            for i,source in enumerate(list(node.input)):
                scale=float(attrs[f'scale_x_{i}'])
                if scale==target:continue
                # Encoded weight64/scale64 is exactly one. This realizes the
                # same clip(floor(x*target/source+.5)) as the QCat quantizer.
                shift=math.log2(scale)+6-math.log2(target)
                if shift<0:raise ValueError('Identity requant shift outside supported range')
                name=node.name+f'_requant_{i}';weight=name+'_weight';output=name+'_output'
                tensor=numpy_helper.from_array(np.full((co,1,1,1),64,np.int8),weight)
                graph.graph.initializer.append(tensor);initializers[weight]=tensor
                nodes.append(helper.make_node('QConv2d',[source,weight],[output],name=name,domain='linger',
                    data_bits=8,o_bits=8,parameter_bits=8,group=co,scale_x=scale,scale_w=64.,scale_o=target,
                    kernel_shape=[1,1],strides=[1,1],pads=[0,0,0,0],dilations=[1,1],platform='venus',quant_mode='floor_add'))
                producers[output]=nodes[-1]
                node.input[i]=output
                next(a for a in node.attribute if a.name==f'scale_x_{i}').f=target
                changes.append(dict(cat=node.name,input=i,channels=co,from_scale=scale,to_scale=target))
        nodes.append(node)
    del graph.graph.node[:];graph.graph.node.extend(nodes)
    return changes


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','toolchain','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Preserve prior evidence')
    args.output.mkdir(parents=True)
    for name in ['venus.yaml','encoders-quant.pth']:shutil.copy2(args.source/name,args.output/name)
    graph=onnx.load(str(args.source/'encoders-int8.onnx'));changes=normalize_concat(graph)
    onnx.save(graph,str(args.output/'encoders-int8.onnx'))
    cmd=[sys.executable,'-m','tpacker.tpacker','-g',str(args.output/'encoders-int8.onnx'),'-o',str(args.output/'encoders.bin'),
         '-p','venus','-r','393216','--psramsize','6291456','--threshold1','29696','--threshold2','65536',
         '--threshold3','65536','--threshold4','32768','-d','False']
    with (args.output/'pack.log').open('w') as log:
        packed=subprocess.run(cmd,env={**os.environ,'PYTHONPATH':str(args.toolchain/'tools')},stdout=log,stderr=subprocess.STDOUT)
    report=json.loads((args.source/'report.json').read_text())
    report.update(concat_requant_identity_convolutions=changes,pack_returncode=packed.returncode,
                  weight_split_limit=29696,
                  equivalent_export_of_sha256=hashlib.sha256((args.source/'encoders-int8.onnx').read_bytes()).hexdigest(),
                  resource_bytes=(args.output/'encoders.bin').stat().st_size if (args.output/'encoders.bin').exists() else None)
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print('PACK',packed.returncode,'CHANGES',len(changes),'RESOURCE',report['resource_bytes'])
    if packed.returncode:raise SystemExit(packed.returncode)


if __name__=='__main__':main()
