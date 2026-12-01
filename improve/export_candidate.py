"""Export existing AP ABI and verify C against real validation int8 tokens."""
from __future__ import annotations
import argparse
import ctypes
from pathlib import Path
import shutil
import subprocess
import numpy as np
import torch
from improve.data import SIMULATOR, Tokens, new_directory, read_json, sha256, write_json
from improve.evaluate import load_fusion


def header(state: dict[str,torch.Tensor]) -> str:
    lines=['/* Generated AP parameters; source checkpoint recorded in report.json. */',
           '#ifndef EDGE_WEIGHTS_H','#define EDGE_WEIGHTS_H']
    for name,value in state.items():
        values=value.detach().cpu().numpy().reshape(-1)
        if not np.isfinite(values).all():raise ValueError('Nonfinite AP weights')
        symbol='ea_'+name.replace('.','_')
        lines.append(f'static const float {symbol}[{len(values)}] = {{')
        for i in range(0,len(values),8):
            lines.append(','.join(format(float(x),'.9e')+'f' for x in values[i:i+8])+',')
        lines.append('};')
    return '\n'.join(lines+['#endif',''])


def verify_c(model: torch.nn.Module,dataset: Tokens,output: Path,compiler: str) -> dict:
    # Compile only the local trusted, already deployed C implementation.
    suffix='.dll' if __import__('os').name=='nt' else '.so'
    library=output/('edge_fusion'+suffix)
    command=[compiler,'-std=c99','-Wall','-Wextra','-Werror','-O2','-shared',
             str(output/'edge_fusion.c'),'-o',str(library),'-lm']
    if suffix=='.so':command.insert(1,'-fPIC')
    subprocess.run(command,check=True,capture_output=True,text=True)
    lib=ctypes.CDLL(str(library.resolve()))
    array=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    lib.edge_fusion.argtypes=[array,array,ctypes.c_int,ctypes.c_int,array]
    lib.edge_fusion.restype=ctypes.c_int
    # All validation clips, not only one successful class example.
    maximum=0.;cases=0
    with torch.no_grad():
        for i in range(len(dataset)):
            a,v,_=dataset[i];aa=np.ascontiguousarray(a.numpy());vv=np.ascontiguousarray(v.numpy())
            for mask in ((1,1),(1,0),(0,1)):
                out=np.empty(8,np.float32)
                if lib.edge_fusion(aa,vv,*mask,out)!=0:raise RuntimeError('C inference failed')
                ref=model(a[None],v[None],torch.tensor([mask],dtype=torch.float32)).numpy()[0]
                np.testing.assert_allclose(out,ref,atol=1e-4,rtol=1e-4)
                if out.argmax()!=ref.argmax():raise RuntimeError('C/Python argmax differs')
                maximum=max(maximum,float(np.abs(out-ref).max()));cases+=1
            if lib.edge_fusion(aa,vv,0,0,out)!=-2:raise RuntimeError('Double-invalid guard failed')
            bad=aa.copy();bad.flat[0]=np.nan
            if lib.edge_fusion(bad,vv,1,1,out)!=-3:raise RuntimeError('Nonfinite guard failed')
            if lib.edge_fusion(bad,vv,0,1,out)!=0:raise RuntimeError('Invalid audio must be ignored')
    return dict(passed=True,cases=cases,max_abs_error=maximum,compiler=compiler)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','baseline','tokens','quant','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cc',default='gcc')
    p.add_argument('--skip-c-check',action='store_true',help='Header preparation only; marks artifact unverified')
    p.add_argument('--allow-no-improvement',action='store_true',help='Diagnostic export, never counts as a gain')
    args=p.parse_args();torch.set_num_threads(2)
    dataset=Tokens(args.tokens,'validation');provenance=dataset.manifest['provenance']
    model,metadata=load_fusion(args.checkpoint,dataset)
    if not metadata or metadata.get('synthetic_smoke') or provenance['backend']!=SIMULATOR:
        raise ValueError('Only real quantized-token adaptation can be exported')
    saved=read_json(args.checkpoint.parent/'report.json')
    if saved.get('stage')!='complete' or saved['checkpoint_sha256']!=sha256(args.checkpoint):
        raise ValueError('Candidate training report incomplete or mismatched')
    if not metadata['improved_over_baseline'] and not args.allow_no_improvement:
        raise ValueError('No validation improvement; preserve baseline')
    if sha256(args.baseline)!=metadata['baseline_checkpoint_sha256']:
        raise ValueError('Wrong baseline checkpoint')
    baseline=torch.load(args.baseline,map_location='cpu',weights_only=False)
    for key,value in model.state_dict().items():
        if key.startswith('encoders.') and not torch.equal(value,baseline['model'][key].cpu()):
            raise ValueError('Encoder changed; old NPU graph cannot be reused')
    if sha256(args.quant/'encoders.bin')!=metadata['encoder_sha256']:
        raise ValueError('Quantized graph differs from training tokens')
    output=new_directory(args.output)
    (output/'edge_weights.h').write_text(header(model.fusion.state_dict()),encoding='utf-8')
    edge=Path(__file__).resolve().parents[1]/'edge'
    for name in ('edge_fusion.c','edge_fusion.h'):shutil.copy2(edge/name,output/name)
    c_report=dict(passed=False,reason='explicit --skip-c-check')
    if not args.skip_c_check:c_report=verify_c(model.fusion,dataset,output,args.cc)
    write_json(output/'report.json',dict(c_verification=c_report,checkpoint_sha256=sha256(args.checkpoint),
               encoder_sha256=metadata['encoder_sha256'],cnn_weights_unchanged=True,
               weights_sha256=sha256(output/'edge_weights.h'),
               weights_bytes=sum(x.numel()*4 for x in model.fusion.state_dict().values()),
               board_verified=False,firmware_built=False,testing_accessed=False,
               improved_over_baseline=metadata['improved_over_baseline']))
    print('AP_EXPORT_COMPLETE c_verified=',c_report['passed'],'board_verified=False')


if __name__=='__main__':main()
