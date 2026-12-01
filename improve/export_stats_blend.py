"""Export a frozen seed7 mixture, with unchanged encoders and exact old single modes."""
from __future__ import annotations
import argparse
import ctypes
from pathlib import Path
import shutil
import subprocess
import numpy as np
import torch
from improve.stats_blend import StatsBlend,fold_linear
from improve.independent_heads import IndependentHead
from improve.supervised import build_student
from improve.export_candidate import header
from improve.data import Tokens,sha256,read_json,write_json
from improve.evaluation import evaluate_fusion


def head_header(audio: IndependentHead,video: IndependentHead) -> str:
    lines=['/* Training normalization folded into two FP32 linear heads. */',
           '#ifndef EDGE_STATS_WEIGHTS_H','#define EDGE_STATS_WEIGHTS_H']
    for name,head in (('audio',audio),('video',video)):
        for suffix,value in zip(('weight','bias'),fold_linear(head)):
            values=value.detach().cpu().numpy().reshape(-1)
            lines.append(f'static const float sb_{name}_{suffix}[{len(values)}] = {{')
            for i in range(0,len(values),8):lines.append(','.join(format(float(x),'.9e')+'f' for x in values[i:i+8])+',')
            lines.append('};')
    return '\n'.join(lines+['#endif',''])


def load_candidate(checkpoint: Path,heads: Path) -> tuple[StatsBlend,dict]:
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    student=build_student(ck['config']).eval();student.load_state_dict(ck['model'],strict=True)
    loaded=[];sources={}
    for mode,length in (('audio',10),('video',3)):
        path=heads/(mode+'.pth');head_ck=torch.load(path,map_location='cpu',weights_only=False)
        if head_ck['family']!='stats_linear' or head_ck['mode']!=mode:raise ValueError('Wrong frozen head family/mode')
        model=IndependentHead('stats_linear',torch.zeros(1,length,64))
        model.load_state_dict(head_ck['model'],strict=True);loaded.append(model.eval())
        sources[mode]=sha256(path)
    return StatsBlend(student.fusion,*loaded).eval(),dict(checkpoint_sha256=sha256(checkpoint),head_sha256=sources)


def verify_c(model: StatsBlend,dataset: Tokens,output: Path,compiler: str) -> dict:
    library=output/'stats-blend.so'
    subprocess.run([compiler,'-std=c99','-Wall','-Wextra','-Werror','-O2','-ffp-contract=off','-fPIC','-shared',
                    str(output/'edge_fusion.c'),'-o',str(library),'-lm'],check=True,capture_output=True,text=True)
    lib=ctypes.CDLL(str(library.resolve()));array=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    lib.edge_fusion.argtypes=[array,array,ctypes.c_int,ctypes.c_int,array];lib.edge_fusion.restype=ctypes.c_int
    lib.edge_attention_fusion.argtypes=lib.edge_fusion.argtypes;lib.edge_attention_fusion.restype=ctypes.c_int
    max_logit=0.;max_probability=0.;cases=0;single_bit_exact=True
    with torch.no_grad():
        for i in range(len(dataset)):
            a,v,_=dataset[i];aa=np.ascontiguousarray(a.numpy());vv=np.ascontiguousarray(v.numpy())
            for mask in ((1,1),(1,0),(0,1)):
                out=np.empty(8,np.float32)
                if lib.edge_fusion(aa,vv,*mask,out)!=0:raise RuntimeError('C inference failed')
                ref=model(a[None],v[None],torch.tensor([mask])).numpy()[0]
                np.testing.assert_allclose(out,ref,atol=1e-4,rtol=1e-4)
                prob=torch.from_numpy(out).softmax(0).numpy();rp=torch.from_numpy(ref).softmax(0).numpy()
                np.testing.assert_allclose(prob,rp,atol=1e-5,rtol=1e-5)
                if out.argmax()!=ref.argmax():raise RuntimeError('Changed argmax')
                max_logit=max(max_logit,float(np.max(np.abs(out-ref))))
                max_probability=max(max_probability,float(np.max(np.abs(prob-rp))));cases+=1
                if mask!=(1,1):
                    old=np.empty(8,np.float32);assert lib.edge_attention_fusion(aa,vv,*mask,old)==0
                    single_bit_exact &= np.array_equal(out,old)
            assert lib.edge_fusion(aa,vv,0,0,out)==-2
            assert lib.edge_fusion(aa,vv,2,1,out)==-1
            bad=aa.copy();bad.flat[0]=np.nan
            assert lib.edge_fusion(bad,vv,1,1,out)==-3
            assert lib.edge_fusion(bad,vv,0,1,out)==0
    assert single_bit_exact
    return dict(passed=True,cases=cases,max_logit_error=max_logit,max_probability_error=max_probability,
                unchanged_single_modes_bit_exact=single_bit_exact,compiler=compiler)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','heads','tokens','design','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cc',default='gcc');args=p.parse_args();torch.set_num_threads(2)
    if args.output.exists():raise FileExistsError('Immutable export')
    design=read_json(args.design)
    if design['fixed_blend_joint_weight']!=.75 or design['fixed_single_audio_share']!=.5:raise ValueError('Blend changed')
    if args.heads.name!='stats_linear-7':raise ValueError('Keep predeclared seed7')
    data=Tokens(args.tokens,'validation');model,identity=load_candidate(args.checkpoint,args.heads)
    if data.manifest['provenance']['backend']!='thinker_venus_c_simulator':raise ValueError('Real quantized tokens required')
    if data.manifest['provenance']['checkpoint_sha256']!=identity['checkpoint_sha256']:raise ValueError('Wrong encoder checkpoint')
    if sha256(args.tokens/'manifest.json')!=design['token_manifest_sha256']:raise ValueError('Wrong data selection')
    result=evaluate_fusion(model,data)
    if abs(result['results']['both']['accuracy']-.7196652719665272)>1e-12:raise ValueError('Frozen candidate changed')
    args.output.mkdir(parents=True)
    write_json(args.output/'freeze.json',dict(**identity,blend=[.75,.125,.125],seed=7,
        design_sha256=sha256(args.design),testing_accessed=False,cnn_weights_unchanged=True))
    (args.output/'edge_weights.h').write_text(header(model.attention.state_dict()))
    (args.output/'edge_stats_weights.h').write_text(head_header(model.audio_head,model.video_head))
    edge=Path(__file__).resolve().parents[1]/'edge'
    shutil.copy2(edge/'edge_fusion.c',args.output/'edge_attention.c')
    shutil.copy2(edge/'edge_fusion.h',args.output/'edge_fusion.h')
    shutil.copy2(Path(__file__).with_name('edge_stats_blend.c'),args.output/'edge_fusion.c')
    c=verify_c(model,data,args.output,args.cc)
    write_json(args.output/'evaluation.json',result)
    saved=dict(c_verification=c,**identity,cnn_weights_unchanged=True,weights_bytes=104736+8256,
        additional_static_workspace_bytes=576,testing_accessed=False,board_verified=False,
        head_weights_sha256=sha256(args.output/'edge_stats_weights.h'),code_sha256=sha256(args.output/'edge_fusion.c'),
        source_sha256=sha256(Path(__file__)),results=result['results'])
    write_json(args.output/'report.json',saved)
    print('STATS_BLEND_EXPORT_VERIFIED',c,flush=True)


if __name__=='__main__':main()
