"""Full 4 methods x 3 seeds, both encoders trainable, no teacher/test access."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from improve.balanced import build_balanced,ogm_coefficients,modulate_convolutions,prototypes,pmr_terms
from improve.supervised import DirectCache
from improve.data import actor_id,sha256,write_json
from improve.evaluation import probability_metrics
from improve.train_fusion import set_seed

ROOT=Path('/root/av-emotion-stage7-20261102')

def tensor_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        x=value.detach().cpu().contiguous();h.update(name.encode());h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def evaluate(model,data,rows):
    model.eval();a,v,y=data;outputs={m:[] for m in ('both','audio','video')}
    for ids in torch.arange(len(y),device=y.device).split(32):
        aa,vv=model.features(a[ids],v[ids])
        for mode,mask in [('both',(1,1)),('audio',(1,0)),('video',(0,1))]:
            logits=model.fusion(aa,vv,torch.tensor(mask,device=a.device).expand(len(ids),-1))
            outputs[mode].append(logits.softmax(1).cpu())
    probabilities={m:torch.cat(x).numpy() for m,x in outputs.items()}
    return dict(backend='FP32; both learned encoders + concat; not board accuracy',
        results={m:probability_metrics(y.cpu().tolist(),p) for m,p in probabilities.items()},
        predictions=dict(rows=rows,probabilities={m:p.tolist() for m,p in probabilities.items()}))

def save(model,config,metadata,epoch,path):
    torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        config=config,epoch=epoch,direct_supervised=metadata),path)

@torch.no_grad()
def update_prototypes(model,data,ids,old):
    model.eval();a,v,y=data;aa=[];vv=[]
    for group in ids.split(32):
        at,vt=model.features(a[group],v[group]);aa.append(at.mean(1));vv.append(vt.mean(1))
    return (prototypes(torch.cat(aa),y[ids],8,None if old is None else old[0],.8),
            prototypes(torch.cat(vv),y[ids],8,None if old is None else old[1],.8))

def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    protocol=json.loads((ROOT/'protocol.json').read_text());source=ROOT/'init.pth'
    assert sha256(source)==protocol['source_checkpoint_sha256']
    ck=torch.load(source,map_location='cpu',weights_only=False)
    tr=DirectCache(ROOT/'cache','training');va=DirectCache(ROOT/'cache','validation')
    assert {actor_id(r['id']) for r in tr.rows}.isdisjoint({actor_id(r['id']) for r in va.rows})
    assert len(tr)==936 and len(va)==239 and len(tr.meta['rows'])==1175
    training=tr.tensors('cuda');validation=va.tensors('cuda');tr.close();va.close()
    completed=[];initial_by_seed={};started=time.monotonic()
    for seed in protocol['seeds']:
        for method in protocol['methods']:
            set_seed(seed)
            config={**ck['config'],'fusion_kind':'concat_mean64','teacher_training_only':False,
                    'direct_method':method,'direct_seed':seed}
            model=build_balanced(config).cuda()
            model.encoders.load_state_dict({k[len('encoders.'):]:v for k,v in ck['model'].items() if k.startswith('encoders.')},strict=True)
            for p in model.parameters():p.requires_grad_(True)
            initial=tensor_hash(model.state_dict())
            if seed in initial_by_seed:assert initial==initial_by_seed[seed]
            else:initial_by_seed[seed]=initial
            folder=ROOT/'runs'/f'{method}-{seed}';folder.mkdir(parents=True,exist_ok=False)
            metadata=dict(method=method,seed=seed,source_checkpoint_sha256=sha256(source),initial_tensor_sha256=initial,
                protocol_sha256=sha256(ROOT/'protocol.json'),source_sha256=sha256(Path(__file__)),
                cache_manifest_sha256=sha256(ROOT/'cache/provenance.json'),both_encoders_trainable=True,
                frozen_bn_running_stats=True,teacher_files_opened=False,testing_accessed=False,
                published_model_reproduction=False,selection='development Macro-F1 then accuracy',
                software=dict(torch=torch.__version__,numpy=np.__version__))
            write_json(folder/'config.json',metadata)
            before_a=model.encoders.audio[0][0].weight.detach().clone();before_v=model.encoders.face.conv1[0].weight.detach().clone()
            bn={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
            optimizer=torch.optim.AdamW([dict(params=model.encoders.audio.parameters(),lr=1e-4),
                dict(params=model.encoders.face.parameters(),lr=1e-5),dict(params=model.fusion.parameters(),lr=1e-3)],weight_decay=.005)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda e:.05+.95*(1+np.cos(np.pi*e/100))/2)
            order=torch.Generator(device='cuda').manual_seed(seed+100)
            aug=torch.Generator(device='cuda').manual_seed(seed+200)
            noise=torch.Generator(device='cuda').manual_seed(seed+300)
            rng=np.random.default_rng(seed+400);proto_ids=[]
            labels=training[2].cpu().numpy()
            for label in range(8):
                indices=np.flatnonzero(labels==label);proto_ids.extend(rng.choice(indices,max(2,int(np.ceil(len(indices)*.1))),replace=False).tolist())
            proto_ids=torch.tensor(sorted(proto_ids),device='cuda');proto=None
            write_json(folder/'prototype-subset.json',dict(rows=[tr.rows[i]['id'] for i in proto_ids.cpu().tolist()],training_only=True))
            report=evaluate(model,validation,va.rows);best=(report['results']['both']['macro_f1'],report['results']['both']['accuracy']);best_epoch=0
            write_json(folder/'best-validation.json',report);save(model,config,metadata,0,folder/'best.pth')
            history=[];run_start=time.monotonic()
            for epoch in range(1,101):
                if method=='pmr':proto=update_prototypes(model,training,proto_ids,proto)
                model.train()
                for layer in model.modules():
                    if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
                total=0.;coeffs=[];pces=[];pers=[]
                for ids in torch.randperm(len(tr),device='cuda',generator=order).split(32):
                    a=training[0][ids].clone();v=training[1][ids].clone();y=training[2][ids]
                    flip=torch.rand(len(ids),device='cuda',generator=aug)<.5;v[flip]=v[flip].flip(-1)
                    v=(v+torch.randn((len(ids),1,1,1,1),device='cuda',generator=aug)*.03).clamp_(0,1)
                    a=(a+torch.randn(a.shape,device='cuda',generator=aug)*.01).clamp_(-1,1)
                    optimizer.zero_grad(set_to_none=True);aa,vv=model.features(a,v)
                    logits=model.fusion(aa,vv,torch.ones(len(ids),2,device='cuda'))
                    loss=F.cross_entropy(logits,y)
                    if method=='aux':
                        la=model.fusion(aa,vv,torch.tensor([1,0],device='cuda').expand(len(ids),-1))
                        lv=model.fusion(aa,vv,torch.tensor([0,1],device='cuda').expand(len(ids),-1))
                        loss=(loss+.5*F.cross_entropy(la,y)+.5*F.cross_entropy(lv,y))/2
                    elif method=='pmr':
                        extra,detail=pmr_terms(aa.mean(1),vv.mean(1),y,*proto,early=epoch<=20)
                        loss=loss+extra;pces.append(detail['pce']);pers.append(detail['entropy_penalty'])
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training objective')
                    loss.backward()
                    if method=='ogm_ge':
                        ca,cv=ogm_coefficients(*model.fusion.decompose(aa,vv),y,.8)
                        modulate_convolutions(model.encoders.audio,ca,True,noise)
                        modulate_convolutions(model.encoders.face,cv,True,noise);coeffs.append((ca,cv))
                    nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    optimizer.step();total+=float(loss.detach())*len(ids)
                scheduler.step();report=evaluate(model,validation,va.rows)
                metric=report['results']['both'];key=(metric['macro_f1'],metric['accuracy'])
                if key>best:
                    best=key;best_epoch=epoch;save(model,config,metadata,epoch,folder/'best.pth');write_json(folder/'best-validation.json',report)
                if epoch==100:save(model,config,metadata,epoch,folder/'last.pth');write_json(folder/'last-validation.json',report)
                history.append(dict(epoch=epoch,loss=total/len(tr),seconds=time.monotonic()-run_start,
                    metrics={m:{k:r[k] for k in ('accuracy','macro_f1','balanced_accuracy')} for m,r in report['results'].items()},
                    mean_ogm_coefficients=np.mean(coeffs,0).tolist() if coeffs else None,
                    mean_pce=float(np.mean(pces)) if pces else None,mean_per=float(np.mean(pers)) if pers else None))
                write_json(folder/'history.json',history)
                write_json(ROOT/'status.json',dict(stage='training',method=method,seed=seed,epoch=epoch,completed=len(completed),best_epoch=best_epoch))
                if epoch%5==0:print('TRAIN_EPOCH',method,seed,epoch,round(metric['accuracy'],4),round(metric['macro_f1'],4),round(time.monotonic()-run_start,1),flush=True)
            delta_a=float((model.encoders.audio[0][0].weight-before_a).abs().max());delta_v=float((model.encoders.face.conv1[0].weight-before_v).abs().max())
            assert delta_a>0 and delta_v>0,'Encoder failed to learn'
            for k,value in bn.items():assert torch.equal(value,model.state_dict()[k].cpu()),'BN running state changed'
            selected=json.loads((folder/'best-validation.json').read_text())
            row=dict(**metadata,best_epoch=best_epoch,results=selected['results'],last_results=report['results'],
                best_sha256=sha256(folder/'best.pth'),last_sha256=sha256(folder/'last.pth'),
                audio_first_conv_max_change=delta_a,video_first_conv_max_change=delta_v,
                seconds=time.monotonic()-run_start,deployed=False,board_verified=False)
            write_json(folder/'report.json',row);completed.append(row);write_json(ROOT/'completed.json',completed)
            print('RUN_COMPLETE',method,seed,best_epoch,best,flush=True)
            del model,optimizer,scheduler;torch.cuda.empty_cache()
    write_json(ROOT/'status.json',dict(stage='complete',runs=len(completed),seconds=time.monotonic()-started,testing_accessed=False))
    print('ALL_12_TRAINING_RUNS_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        write_json(ROOT/'status.json',dict(stage='failed',type=type(exc).__name__,error=str(exc)));raise
