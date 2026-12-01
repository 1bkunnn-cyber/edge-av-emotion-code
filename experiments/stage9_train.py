"""Six paired fixed-capacity audio/head adaptations of the deployed model."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import linger
from torch import nn
from torch.nn import functional as F

ROOT=Path('/root/av-emotion-stage9-20261102/attempt3')
PROJECT=ROOT.parent/'project'
CACHE=Path('/root/av-emotion-stage7-20261102/cache')
QUANT=Path('/root/av-emotion-stage3c-eval-20261101/work/relearn-relearn-7-best/quant')
TOKENS=Path('/root/av-emotion-stage4-20261101/tokens')
INIT=Path('/root/av-emotion-stage3-candidate-20261101/selected.pth')
HEADS=Path('/root/av-emotion-stage4-20261101/heads/stats_linear-7')
sys.path.insert(0,str(PROJECT));torch.set_num_threads(2)
from improve.supervised import DirectCache,build_student
from improve.export_stats_blend import load_candidate
from improve.evaluation import probability_metrics
from improve.data import actor_id
import edge.quantize

def write(path,value):
    t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');t.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def tensor_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
class SensorCache(DirectCache):
    def __getitem__(self,index):return (*super().__getitem__(index),torch.zeros(8))
edge.quantize.Cached=SensorCache

def make():
    ck=torch.load(INIT,map_location='cpu',weights_only=False)
    student=build_student(ck['config']).eval();student.load_state_dict(ck['model'],strict=True)
    plain=edge.quantize.fold(student.encoders).audio
    q=edge.quantize.restore_quantized(student.encoders,QUANT,CACHE).audio.eval()
    head,identity=load_candidate(INIT,HEADS)
    for k,v in plain.named_parameters():torch.testing.assert_close(v,dict(q.named_parameters())[k],atol=0,rtol=0)
    return plain,q,head

def features(model,a):return edge.quantize.as_float(model(a)).squeeze(2).transpose(1,2)

def training_mode(model,qat):
    model.eval()
    if qat:
        # Stock aligned integer AvgPool uses its documented STE only in training.
        # Toggle the pool alone; all child quantizers remain eval/fixed-scale.
        from linger.quant.ops.qmodule.qavgpool2d import QAvgPool2d
        for layer in model.modules():
            if isinstance(layer,QAvgPool2d):layer.training=True

@torch.no_grad()
def evaluate(q,head,data,rows):
    q.eval();head.eval();a,v,y=data;probabilities={m:[] for m in ('both','audio','video')}
    for start in range(0,len(y),32):
        aa=features(q,a[start:start+32]);vv=v[start:start+32]
        for mode,mask in [('both',(1,1)),('audio',(1,0)),('video',(0,1))]:
            probabilities[mode].append(head(aa,vv,torch.tensor(mask).expand(len(aa),-1)).softmax(1))
    arrays={m:torch.cat(x).numpy() for m,x in probabilities.items()}
    return dict(results={m:probability_metrics(y.tolist(),p) for m,p in arrays.items()},
        rows=rows,probabilities={m:p.tolist() for m,p in arrays.items()},backend='Vendor fixed-scale fake-quant audio + frozen real-Csim visual + deployed StatsBlend; real Csim confirmation required',
        testing_accessed=False,board_verified=False)

def save(path,q,head,method,seed,epoch):
    torch.save(dict(audio=copy.deepcopy(q.state_dict()),fusion=copy.deepcopy(head.state_dict()),method=method,seed=seed,epoch=epoch,
        source_encoder_sha256=sha(INIT),fixed_quantization=True,visual_encoder_changed=False,kind='deployed_fixed_scale_audio_adaptation'),path)

def main():
    meta=json.loads((CACHE/'index.json').read_text());manifest=json.loads((TOKENS/'manifest.json').read_text())
    assert len(meta['rows'])==len(manifest['rows'])==1175 and all(r['subset']!='testing' for r in meta['rows'])
    mapping={r['id']:i for i,r in enumerate(manifest['rows'])};assert len(mapping)==1175
    assert set(mapping)=={r['id'] for r in meta['rows']}
    for r in meta['rows']:assert (r['label'],r['subset'])==(manifest['rows'][mapping[r['id']]]['label'],manifest['rows'][mapping[r['id']]]['subset'])
    audio=np.load(CACHE/'audio.npy',mmap_mode='r',allow_pickle=False);video=np.load(TOKENS/'video.npy',mmap_mode='r',allow_pickle=False)
    sets={};rowsets={}
    for subset,count in [('training',936),('validation',239)]:
        indices=[i for i,r in enumerate(meta['rows']) if r['subset']==subset];assert len(indices)==count
        rows=[meta['rows'][i] for i in indices];vids=[mapping[r['id']] for r in rows]
        sets[subset]=(torch.from_numpy(np.array(audio[indices])),torch.from_numpy(np.array(video[vids])),torch.tensor([r['label'] for r in rows]))
        rowsets[subset]=rows
    assert {actor_id(r['id']) for r in rowsets['training']}.isdisjoint({actor_id(r['id']) for r in rowsets['validation']})
    plain0,q0,head0=make();baseline=evaluate(q0,head0,sets['validation'],rowsets['validation'])
    assert abs(baseline['results']['both']['accuracy']-172/239)<1e-12
    assert abs(baseline['results']['both']['macro_f1']-.71793430797581)<1e-12
    write(ROOT/'baseline.json',baseline)
    probes=[]
    for method,original in [('fp32',plain0),('qat',q0)]:
        model=copy.deepcopy(original);head=copy.deepcopy(head0);training_mode(model,method=='qat')
        if method=='qat':
            with torch.no_grad():
                pool_train=torch.cat([features(model,b) for b in sets['validation'][0].split(32)])
                pool_eval=torch.cat([features(q0,b) for b in sets['validation'][0].split(32)])
            assert torch.equal(pool_train,pool_eval),'Pool STE forward changed deployment values'
        a,v,y=sets['training'];before=next(model.parameters()).detach().clone()
        probe_ids=torch.randperm(len(y),generator=torch.Generator().manual_seed(7))[:32]
        optimizer=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=1e-5,weight_decay=.005)
        loss=F.cross_entropy(head(features(model,a[probe_ids]),v[probe_ids],torch.ones(32,2)),y[probe_ids])
        loss.backward();nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),5.,error_if_nonfinite=True)
        gradient=float(next(model.parameters()).grad.abs().max());assert gradient>0
        optimizer.step()
        delta=float((next(model.parameters()).detach()-before).abs().max());assert delta>0
        probes.append(dict(method=method,loss=float(loss.detach()),first_conv_change=delta,first_conv_max_gradient=gradient,
            finite_gradients=True,pool_ste_preserves_forward=True))
    write(ROOT/'gradient-probe.json',probes)
    source={str(p.relative_to(PROJECT)):sha(p) for p in PROJECT.rglob('*.py')}
    write(ROOT/'source-manifest.json',source)
    protocol=dict(methods=['fp32','qat'],seeds=[7,17,27],epochs=30,batch_size=32,
        optimizer='AdamW',learning_rates=dict(audio=1e-5,head=3e-5),weight_decay=.005,
        scheduler='cosine to5%',loss='(CEboth+.5CEaudio+.5CEvideo)/2',audio_noise_std=.005,
        selection='same fixed-scale quantized validation Macro-F1 then accuracy',joined_by_clip_id=True,
        current_deployed_encoder_sha256=sha(INIT),current_deployed_head_sha256=sha(Path('/root/av-emotion-stage5-20261101/stats-candidate/candidate.pth')),
        original_visual_encoder_frozen=True,all_quantizer_buffers_fixed=True,pool_training_ste=True,
        teacher_files_opened=False,testing_accessed=False,
        device='cpu',torch=torch.__version__,script_sha256=sha(Path(__file__)),source_manifest_sha256=sha(ROOT/'source-manifest.json'))
    write(ROOT/'protocol.json',protocol)
    completed=[];initials={};overall=time.monotonic()
    for seed in protocol['seeds']:
        for method in protocol['methods']:
            torch.manual_seed(seed);plain=copy.deepcopy(plain0);q=copy.deepcopy(q0);head=copy.deepcopy(head0)
            train_audio=plain if method=='fp32' else q
            initial=tensor_hash({**{'audio.'+k:v for k,v in train_audio.named_parameters()},
                                 **{'head.'+k:v for k,v in head.named_parameters()}})
            if seed in initials:assert initials[seed]==initial
            else:initials[seed]=initial
            buffers={k:v.detach().clone() for k,v in q.named_buffers()};initial_weight=q[0][0].weight.detach().clone()
            folder=ROOT/'runs'/f'{method}-{seed}';folder.mkdir(parents=True,exist_ok=False)
            optimizer=torch.optim.AdamW([dict(params=train_audio.parameters(),lr=1e-5),dict(params=head.parameters(),lr=3e-5)],weight_decay=.005)
            schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda e:.05+.95*(1+math.cos(math.pi*e/30))/2)
            order=torch.Generator().manual_seed(seed+100);aug=torch.Generator().manual_seed(seed+200)
            best=(baseline['results']['both']['macro_f1'],baseline['results']['both']['accuracy']);best_epoch=0
            save(folder/'best.pth',q,head,method,seed,0);write(folder/'best-validation.json',baseline)
            history=[];start=time.monotonic();a,v,y=sets['training']
            for epoch in range(1,31):
                head.train();training_mode(train_audio,method=='qat');total=0.
                for ids in torch.randperm(len(y),generator=order).split(32):
                    aa=(a[ids]+torch.randn(a[ids].shape,generator=aug)*.005).clamp_(-1,1)
                    optimizer.zero_grad(set_to_none=True);at=features(train_audio,aa);vv=v[ids]
                    ce=[]
                    for mask in ((1,1),(1,0),(0,1)):ce.append(F.cross_entropy(head(at,vv,torch.tensor(mask).expand(len(ids),-1)),y[ids]))
                    loss=(ce[0]+.5*ce[1]+.5*ce[2])/2
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                    loss.backward();nn.utils.clip_grad_norm_(list(train_audio.parameters())+list(head.parameters()),5.,error_if_nonfinite=True)
                    optimizer.step();total+=float(loss.detach())*len(ids)
                schedule.step()
                if method=='fp32':
                    with torch.no_grad():
                        for name,value in plain.named_parameters():dict(q.named_parameters())[name].copy_(value)
                for name,value in buffers.items():assert torch.equal(value,dict(q.named_buffers())[name]),'Quantizer buffer changed: '+name
                report=evaluate(q,head,sets['validation'],rowsets['validation']);m=report['results']['both'];key=(m['macro_f1'],m['accuracy'])
                if key>best:
                    best=key;best_epoch=epoch;save(folder/'best.pth',q,head,method,seed,epoch);write(folder/'best-validation.json',report)
                history.append(dict(epoch=epoch,loss=total/len(y),seconds=time.monotonic()-start,
                    metrics={mode:{k:x[k] for k in ('accuracy','macro_f1','balanced_accuracy')} for mode,x in report['results'].items()}))
                write(folder/'history.json',history)
                write(ROOT/'status.json',dict(stage='training',method=method,seed=seed,epoch=epoch,completed=len(completed),best_epoch=best_epoch))
                if epoch%5==0:print('DEPLOYED_TRAIN',method,seed,epoch,round(m['accuracy'],4),round(m['macro_f1'],4),flush=True)
            save(folder/'last.pth',q,head,method,seed,30);write(folder/'last-validation.json',report)
            selected=json.loads((folder/'best-validation.json').read_text())
            # Diagnose rounding loss at selected and last weights, without selecting on FP32.
            direct={}
            for point in ('best','last'):
                checkpoint=torch.load(folder/(point+'.pth'),map_location='cpu',weights_only=False)
                qq=copy.deepcopy(q0);qq.load_state_dict(checkpoint['audio'],strict=True)
                hh=copy.deepcopy(head0);hh.load_state_dict(checkpoint['fusion'],strict=True)
                pp=copy.deepcopy(plain0)
                with torch.no_grad():
                    for name,value in pp.named_parameters():value.copy_(dict(qq.named_parameters())[name])
                direct[point]=evaluate(pp,hh,sets['validation'],rowsets['validation'])
                direct[point]['backend']='FP32 audio + frozen real-Csim visual + same deployed head'
                write(folder/(point+'-fp32-validation.json'),direct[point])
            delta=float((q[0][0].weight.detach()-initial_weight).abs().max());assert delta>0
            row=dict(method=method,seed=seed,best_epoch=best_epoch,results=selected['results'],last_results=report['results'],
                initial_tensor_sha256=initial,first_audio_conv_max_change=delta,quantizer_buffers_unchanged=True,
                direct_fp32_best_results=direct['best']['results'],direct_fp32_last_results=direct['last']['results'],
                best_sha256=sha(folder/'best.pth'),last_sha256=sha(folder/'last.pth'),seconds=time.monotonic()-start,
                testing_accessed=False,teacher_files_opened=False,visual_weights_changed=False,board_verified=False,deployed=False)
            write(folder/'report.json',row);completed.append(row);write(ROOT/'completed.json',completed)
            print('DEPLOYED_RUN_COMPLETE',method,seed,best_epoch,best,flush=True)
    write(ROOT/'status.json',dict(stage='complete',runs=6,seconds=time.monotonic()-overall,testing_accessed=False))
    print('ALL6_DEPLOYED_MODEL_TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        write(ROOT/'status.json',dict(stage='failed',type=type(exc).__name__,error=str(exc)));raise
