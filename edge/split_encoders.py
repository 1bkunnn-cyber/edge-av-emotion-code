"""Exact three-resource lowering of the complete calibrated audio/visual encoders."""
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
import onnx
from onnx import helper

def split_graphs(original, split_tail=False, add_node=None):
 nodes=list(original.graph.node);prod={x:n for n in nodes for x in n.output}
 def scale(t):
  n=prod[t];a={x.name:helper.get_attribute_value(x) for x in n.attribute}
  return float(a['scale_o']) if 'scale_o' in a else float(a['scale_x']) if 'scale_x' in a else scale(n.input[0])
 stage2=next(n for n in nodes if n.op_type=='QAdd' and (add_node is None or n.name==add_node)).output[0]
 stage4_first=next(n for n in nodes if n.op_type=='QConv2d' and 'face.stage4.0.branch1.0.weight' in n.input)
 stage3=stage4_first.input[0]
 audio_end=prod['audio_tokens'].input[0];face_end=prod['face_token'].input[0]
 specs=[([],[(audio_end,'audio_tokens',[1,64,1,10]),(stage2,'stage2_bridge',[1,116,14,14])]),
        ([(stage2,'stage2_input',[1,116,14,14])],[(stage3,'stage3_bridge',[1,232,7,7])]),
        ([(stage3,'stage3_input',[1,232,7,7])],[(face_end,'face_token',[1,64,1,1])])]
 if split_tail:
  tail=next(n for n in nodes if n.op_type=='QConv2d' and 'face.conv5.0.weight' in n.input).input[0]
  specs[-1:]=[
   ([(stage3,'stage3_input',[1,232,7,7])],[(tail,'stage4_bridge',[1,464,4,4])]),
   ([(tail,'stage4_input',[1,464,4,4])],[(face_end,'face_token',[1,64,1,1])])]
 quant=next(n for n in nodes if n.op_type=='Quant' and n.input[0]=='face')
 result=[]
 for bridge,outputs in specs:
  stop={x[0] for x in bridge};needed=set()
  def visit(t):
   if t in needed:return
   needed.add(t)
   if t not in stop and t in prod:
    for source in prod[t].input:visit(source)
  for t,_,_ in outputs:visit(t)
  g=copy.deepcopy(original)
  kept=[copy.deepcopy(n) for n in nodes if any(t in needed for t in n.output) and not any(t in stop for t in n.output)]
  ins=[copy.deepcopy(x) for x in original.graph.input if x.name in needed]
  prefix=[]
  for cut,name,shape in bridge:
   assert cut in needed
   q=copy.deepcopy(quant);q.name=name+'_quant';q.input[:]=[name];q.output[:]=[cut]
   next(x for x in q.attribute if x.name=='scale_x').f=scale(cut)
   prefix.append(q);ins.append(helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape))
  outs=[]
  for cut,name,shape in outputs:
   kept.append(helper.make_node('Dequant',[cut],[name],name=name+'_dequant',domain='linger',scale_o=scale(cut)))
   outs.append(helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,shape))
  initializers=[copy.deepcopy(x) for x in g.graph.initializer if x.name in needed]
  del g.graph.node[:];g.graph.node.extend(prefix+kept)
  del g.graph.input[:];g.graph.input.extend(ins)
  del g.graph.output[:];g.graph.output.extend(outs)
  del g.graph.initializer[:];g.graph.initializer.extend(initializers)
  result.append(g)
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['quant','reference','toolchain','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--io-threshold',type=int,choices=[32768,131072],default=131072)
 p.add_argument('--split-tail',action='store_true')
 a=p.parse_args();a.quant=a.quant.resolve();a.reference=a.reference.resolve();a.toolchain=a.toolchain.resolve();a.output=a.output.resolve()
 if a.output.exists():raise FileExistsError('Preserve previous lowering evidence')
 a.output.mkdir(parents=True)
 sys.path.insert(0,str(a.toolchain/'tools'))
 from tvalidator.thinker_runner import ThinkerRunner
 graphs=split_graphs(onnx.load(str(a.quant/'encoders-int8.onnx')),a.split_tail)
 stages=[];bundle=bytearray()
 for i,g in enumerate(graphs):
  folder=a.output/f'stage{i}';folder.mkdir();onnx.save(g,str(folder/'graph.onnx'))
  cmd=[sys.executable,'-m','tpacker.tpacker','-g',str(folder/'graph.onnx'),'-o',str(folder/'model.bin'),'-p','venus','-r','393216','--psramsize','6291456','--threshold1','29696','--threshold2','65536','--threshold3','65536','--threshold4',str(a.io_threshold),'-m','params:flash','-d','False']
  with (folder/'pack.log').open('w') as log:
   subprocess.run(cmd,env={**os.environ,'PYTHONPATH':str(a.toolchain/'tools')},stdout=log,stderr=subprocess.STDOUT,check=True)
  b=(folder/'model.bin').read_bytes();tensor_offset=struct.unpack_from('<I',b,24)[0];op_offset=struct.unpack_from('<I',b,32)[0]
  tensors=struct.unpack_from('<I',b,tensor_offset)[0]
  # Conservative stage budget, not a claimed CP tensor-count limit.
  if tensors>255:raise RuntimeError(f'Stage{i} exceeds the chosen255-tensor budget')
  bundle.extend(b'\0'*((-len(bundle))%64));offset=len(bundle);bundle.extend(b)
  stages.append(dict(stage=i,offset=offset,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),crc=struct.unpack_from('<I',b,16)[0],tensors=tensors,ops=struct.unpack_from('<H',b,op_offset)[0],inputs=[x.name for x in g.graph.input],outputs=[x.name for x in g.graph.output]))
  print('SPLIT_STAGE',json.dumps(stages[-1]),flush=True)
 rows=[]
 def run(stage,inputs,case):
  folder=a.output/f'stage{stage}'
  os.chdir(case)
  with (case/f'stage{stage}.log').open('w') as log,contextlib.redirect_stdout(log):
   runner=ThinkerRunner(str(a.toolchain/'bin/libthinker.so'),'venus');assert runner.load_model(thinker_res_path=str(folder/'model.bin'))
   runner.run(inputs);out=[np.array(x,copy=True) for x in runner.get_output()]
   input_q=[float(x.scale_) for x in runner._input_info_list];output_q=[float(x.scale_) for x in runner._output_info_list]
   runner.finalize()
  stages[stage]['input_q']=input_q;stages[stage]['output_q']=output_q
  return out
 for ref in sorted(a.reference.glob('case-*-frame-*')):
  case=a.output/ref.name;case.mkdir()
  audio=np.fromfile(ref/'audio-input.bin',np.int8).reshape(1,1,10,160)
  face=np.fromfile(ref/'face-input.bin',np.int8).reshape(1,3,112,112)
  first=run(0,[audio,face],case);second=run(1,[first[1]],case);third=run(2,[second[0]],case)
  chain=[*first,*second,*third]
  if a.split_tail:
   third=run(3,[third[0]],case);chain.extend(third)
  errors=[]
  for out,name in [(first[0],'audio_tokens'),(third[0],'face_token')]:
   expected=np.fromfile(ref/(name+'-output.bin'),np.int8).reshape(out.shape)
   errors.append(int(np.abs(out.astype(np.int16)-expected.astype(np.int16)).max()))
   assert errors[-1]==0,(ref.name,name,errors)
  hashes=[]
  for out in chain:
   h=2166136261
   for byte in out.tobytes():h=((h^byte)*16777619)&0xffffffff
   hashes.append(h)
  rows.append(dict(case=ref.name,max_lsb=errors,fnv1a=hashes))
 report=dict(diagnostic_only=True,equivalent_full_encoder=True,weights_unchanged=True,stages=stages,cnn_cases=len(rows),max_lsb=max(max(r['max_lsb']) for r in rows),cases=rows,board_verified=False,test_used=False)
 (a.output/'models.bundle').write_bytes(bundle)
 report['bundle_sha256']=hashlib.sha256(bundle).hexdigest();report['bundle_bytes']=len(bundle)
 (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('SPLIT_ALL_EXACT',report['cnn_cases'],report['max_lsb'],flush=True)

if __name__=='__main__':main()
