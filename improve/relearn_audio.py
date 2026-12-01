"""Relearn audio and fusion with frozen real-int8 visual tokens, without KD."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from improve.data import Tokens,sha256,new_directory,training_pair,write_json
from improve.evaluation import probability_metrics
from improve.supervised import AuxiliaryHeads,DirectCache,build_student,student_checkpoint
from improve.train_fusion import set_seed


def initialize(checkpoint: dict) -> nn.Module:
    config={**checkpoint['config'],'audio_width':'wide32_64'}
    student=build_student(config)
    prefix='encoders.face.'
    face={k[len(prefix):]:v for k,v in checkpoint['model'].items() if k.startswith(prefix)}
    student.encoders.face.load_state_dict(face,strict=True)
    for parameter in student.encoders.face.parameters():parameter.requires_grad_(False)
    return student


def input_tensors(raw: DirectCache,tokens: Tokens,device: str) -> tuple[torch.Tensor,...]:
    if [(r['id'],r['label']) for r in raw.rows]!=[(r['id'],r['label']) for r in tokens.rows]:
        raise ValueError('Raw audio and frozen visual token IDs/labels differ')
    audio=torch.from_numpy(np.array(raw.audio[raw.ids])).to(device)
    visual=torch.from_numpy(np.array(tokens.video[tokens.indices])).to(device)
    labels=torch.tensor([r['label'] for r in raw.rows],device=device)
    if not torch.isfinite(audio).all():raise ValueError('Nonfinite input audio')
    raw.close();return audio,visual,labels


@torch.no_grad()
def evaluate(student: nn.Module,data: tuple[torch.Tensor,...],rows: list[dict]) -> dict:
    student.eval();audio,visual,y=data;all_logits={mode:[] for mode in ('both','audio','video')}
    for start in range(0,len(audio),64):
        a=student.encoders.audio(audio[start:start+64]).squeeze(2).transpose(1,2);v=visual[start:start+64]
        for mode,mask in (('both',(1,1)),('audio',(1,0)),('video',(0,1))):
            valid=torch.tensor(mask,device=a.device).float().expand(len(a),-1)
            all_logits[mode].append(student.fusion(a,v,valid).cpu())
    probabilities={m:torch.cat(z).softmax(1).numpy() for m,z in all_logits.items()};labels=y.cpu().tolist()
    return dict(backend='FP32 trained audio + frozen real C-simulator visual tokens; diagnostic only',
        results={m:probability_metrics(labels,p) for m,p in probabilities.items()},
        clips=[dict(id=r['id'],label=r['label'],probabilities={m:p[i].tolist() for m,p in probabilities.items()}) for i,r in enumerate(rows)])


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','tokens','checkpoint','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=7);parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--device',default='cuda');args=parser.parse_args()
    if args.epochs<1:parser.error('Positive epochs required')
    set_seed(args.seed);torch.set_num_threads(2)
    qt=Tokens(args.tokens,'training');qv=Tokens(args.tokens,'validation');training_pair(qt,qv)
    if qt.manifest['provenance']['checkpoint_sha256']!=sha256(args.checkpoint):raise ValueError('Wrong frozen visual source')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('accuracy_adaptation'):raise ValueError('Use the original source checkpoint')
    tr=DirectCache(args.cache,'training');va=DirectCache(args.cache,'validation')
    training=input_tensors(tr,qt,args.device);validation=input_tensors(va,qv,args.device)
    student=initialize(ck).to(args.device);aux=AuxiliaryHeads().to(args.device)
    parameters=list(student.encoders.audio.parameters())+list(student.fusion.parameters())+list(aux.parameters())
    optimizer=torch.optim.AdamW(parameters,lr=.001,weight_decay=.005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=1e-5)
    output=new_directory(args.output)
    config={**ck['config'],'audio_width':'wide32_64','teacher_training_only':False,'direct_method':'relearn_audio'}
    metadata=dict(source_sha256=sha256(Path(__file__)),checkpoint_sha256=sha256(args.checkpoint),seed=args.seed,
        token_manifest_sha256=sha256(args.tokens/'manifest.json'),frozen_visual_encoder=True,
        teacher_logits_opened=False,testing_accessed=False,audio_bn_statistics='training real inputs',
        validation_backend='hybrid diagnostic; final selection requires newly quantized CNN and C simulator',
        software=dict(torch=torch.__version__,numpy=np.__version__))
    write_json(output/'config.json',metadata);best=(-1.,-1.);best_epoch=0;history=[];started=time.monotonic()
    generator=torch.Generator(device=args.device).manual_seed(args.seed)
    for epoch in range(1,args.epochs+1):
        student.train();student.encoders.face.eval();aux.train();total=0.
        for ids in torch.randperm(len(qt),device=args.device,generator=generator).split(64):
            audio=(training[0][ids]+torch.randn_like(training[0][ids])*.01).clamp(-1,1)
            v=training[1][ids];y=training[2][ids]
            optimizer.zero_grad(set_to_none=True)
            a=student.encoders.audio(audio).squeeze(2).transpose(1,2)
            ce=lambda z:F.cross_entropy(z,y,label_smoothing=.05)
            outputs={m:student.fusion(a,v,torch.tensor(mask,device=a.device).float().expand(len(a),-1))
                for m,mask in (('both',(1,1)),('audio',(1,0)),('video',(0,1)))}
            loss=(ce(outputs['both'])+.25*ce(outputs['audio'])+.25*ce(outputs['video'])+
                  .5*ce(aux.audio(a.mean(1)))+.25*ce(aux.video(v.mean(1))))/2.25
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite relearning loss')
            loss.backward();nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach())*len(ids)
        scheduler.step();report=evaluate(student,validation,qv.rows);metric=report['results']['both'];key=(metric['macro_f1'],metric['accuracy'])
        if key>best:
            best=key;best_epoch=epoch;torch.save(student_checkpoint(student,config,epoch,metadata),output/'best.pth')
            write_json(output/'selected-validation.json',report)
        if epoch in (25,50,args.epochs):
            torch.save(student_checkpoint(student,config,epoch,metadata),output/f'epoch-{epoch:03d}.pth')
        row=dict(epoch=epoch,seconds=time.monotonic()-started,loss=total/len(qt),
            validation={m:{k:v[k] for k in ('accuracy','macro_f1')} for m,v in report['results'].items()})
        history.append(row);write_json(output/'history.json',history)
        write_json(output/'state.json',dict(stage='training',epoch=epoch,best_epoch=best_epoch))
        if epoch%5==0:print('RELEARN_EPOCH',args.seed,row,flush=True)
    for name,value in student.encoders.face.state_dict().items():
        if not torch.equal(value.cpu(),ck['model']['encoders.face.'+name].cpu()):raise RuntimeError('Frozen visual encoder changed')
    selected=torch.load(output/'best.pth',map_location='cpu',weights_only=False)
    write_json(output/'report.json',dict(**metadata,stage='complete',selected_epoch=best_epoch,
        results=__import__('json').loads((output/'selected-validation.json').read_text())['results'],
        checkpoint_sha256_selected=sha256(output/'best.pth'),deployed=False,board_verified=False))
    write_json(output/'state.json',dict(stage='complete',best_epoch=best_epoch))
    print('RELEARN_COMPLETE',args.seed,best_epoch,best,flush=True)


if __name__=='__main__':main()
