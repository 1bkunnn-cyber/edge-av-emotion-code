"""Teacher-free encoder/fusion training with explicit auxiliary gradient controls."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from edge.model import EdgeStudent,block
from improve.data import MODES, actor_id, new_directory, read_json, sha256, validate_rows, write_json
from improve.evaluation import probability_metrics
from improve.train_fusion import set_seed


class DirectCache(Dataset):
    """Read only sensor tensors; teacher logits are never opened."""
    def __init__(self,path: Path,subset: str):
        if subset not in ('training','validation'):
            raise ValueError('Direct training permits training/validation only')
        self.meta=read_json(path/'index.json');validate_rows(self.meta['rows'])
        if self.meta.get('visual_normalization')!='zero_one':
            raise ValueError('Expected frozen BGR zero_one normalization')
        self.ids=[i for i,r in enumerate(self.meta['rows']) if r['subset']==subset]
        self.rows=[self.meta['rows'][i] for i in self.ids]
        if not self.ids:raise ValueError('Empty split')
        self.audio=np.load(path/'audio.npy',mmap_mode='r',allow_pickle=False)
        self.faces=np.load(path/'faces.npy',mmap_mode='r',allow_pickle=False)
        n=len(self.meta['rows'])
        if self.audio.shape!=(n,1,10,160) or self.faces.shape!=(n,3,3,112,112):
            raise ValueError('Frozen sensor tensor shape mismatch')
        if self.audio.dtype!=np.float32 or self.faces.dtype!=np.uint8:
            raise ValueError('Frozen sensor tensor dtype mismatch')

    def __len__(self) -> int:return len(self.ids)

    def __getitem__(self,index: int) -> tuple[torch.Tensor,torch.Tensor,int]:
        i=self.ids[index]
        return torch.from_numpy(self.audio[i].copy()),torch.from_numpy(self.faces[i].astype(np.float32)/255),self.rows[index]['label']

    def close(self) -> None:
        for array in (self.audio,self.faces):
            mapping=getattr(array,'_mmap',None)
            if mapping is not None:mapping.close()

    def tensors(self,device: str) -> tuple[torch.Tensor,...]:
        audio=torch.from_numpy(np.array(self.audio[self.ids])).to(device)
        faces=torch.from_numpy(np.array(self.faces[self.ids])).to(device).float().div_(255)
        labels=torch.tensor([r['label'] for r in self.rows],device=device)
        if not torch.isfinite(audio).all():raise ValueError('Nonfinite selected audio')
        return audio,faces,labels


class AuxiliaryHeads(nn.Module):
    def __init__(self):
        super().__init__();self.audio=nn.Linear(64,8);self.video=nn.Linear(64,8)


def widen_audio(original: nn.Sequential) -> nn.Sequential:
    """Duplicate channels with cancelling perturbations; no teacher loss."""
    device=original[0][0].weight.device
    result=nn.Sequential(block(1,32),block(32,64),nn.Conv2d(64,64,1),nn.ReLU(),
                         nn.AvgPool2d((3,4),stride=(1,4))).to(device)
    with torch.no_grad():
        result[0][0].weight.copy_(original[0][0].weight.repeat(2,1,1,1))
        for index in (0,1):
            old=original[index][1];new=result[index][1]
            for name in ('weight','bias','running_mean','running_var'):
                getattr(new,name).copy_(getattr(old,name).repeat(2))
            new.num_batches_tracked.copy_(old.num_batches_tracked)
        old=original[1][0].weight
        weights=old.repeat(2,2,1,1)/2
        noise=torch.randn_like(weights[:,:16])*(old.std()*.02)
        weights[:,:16]+=noise;weights[:,16:]-=noise
        result[1][0].weight.copy_(weights)
        old=original[2].weight;weights=old.repeat(1,2,1,1)/2
        noise=torch.randn_like(old)*(old.std()*.02)
        weights[:,:32]+=noise;weights[:,32:]-=noise
        result[2].weight.copy_(weights);result[2].bias.copy_(original[2].bias)
    return result.train(original.training)


def build_student(config: dict) -> EdgeStudent:
    model=EdgeStudent(config.get('variant','tiny'))
    width=config.get('audio_width','original')
    if width=='wide32_64':model.encoders.audio=widen_audio(model.encoders.audio)
    elif width!='original':raise ValueError('Unknown audio width')
    return model


def objectives(student: EdgeStudent,aux: AuxiliaryHeads,audio: torch.Tensor,
               video: torch.Tensor,labels: torch.Tensor) -> dict[str,torch.Tensor]:
    a,v=student.features(audio,video)
    logits={name:student.fusion(a,v,torch.tensor(mask,device=a.device).float().expand(len(a),-1)) for name,mask in MODES.items()}
    ce=lambda z:F.cross_entropy(z,labels,label_smoothing=.05)
    return dict(both=ce(logits['both']),
        audio=.5*(ce(logits['audio'])+ce(aux.audio(a.mean(1)))),
        video=.5*(ce(logits['video'])+ce(aux.video(v.mean(1)))))


def integrate_gradients(primary: list[torch.Tensor],auxiliary: list[torch.Tensor],gamma: float=1.5) -> tuple[list[torch.Tensor],dict]:
    """Two-objective conflict-aware direction; not an unmodified MMPareto copy."""
    if len(primary)!=len(auxiliary) or not primary or gamma<=0:
        raise ValueError('Mismatched gradients')
    if any(p.shape!=a.shape for p,a in zip(primary,auxiliary)):
        raise ValueError('Invalid or nonfinite gradients')
    pvector=torch.cat([p.reshape(-1) for p in primary]);avector=torch.cat([a.reshape(-1) for a in auxiliary])
    if not torch.isfinite(pvector).all() or not torch.isfinite(avector).all():
        raise ValueError('Invalid or nonfinite gradients')
    p2=pvector.square().sum();a2=avector.square().sum();dot=(pvector*avector).sum()
    cosine=float(dot/(p2*a2).sqrt().clamp_min(1e-20))
    denominator=p2+a2-2*dot
    weight=float(((a2-dot)/denominator.clamp_min(1e-20)).clamp(0,1)) if cosine<0 else .5
    merged=[2*(weight*p+(1-weight)*a) for p,a in zip(primary,auxiliary)]
    norm=(2*(weight*pvector+(1-weight)*avector)).norm()
    reference=(pvector+avector).norm()
    scale=gamma*max(1.,float(reference/norm.clamp_min(1e-20))) if float(norm)>1e-15 else 0.
    result=[g*scale for g in merged]
    return result,dict(cosine=cosine,primary_weight=weight,merged_norm=float(norm),scale=scale)


def backward_objectives(student: EdgeStudent,losses: dict[str,torch.Tensor],method: str) -> dict:
    if method not in ('joint','aux','conflict'):raise ValueError('Unknown method')
    if method=='joint':losses['both'].backward();return {}
    groups={'audio':list(student.encoders.audio.parameters()),'video':list(student.encoders.face.parameters())}
    gathered={};stats={}
    for mode,parameters in groups.items():
        gradients=[]
        for name in ('both',mode):
            values=torch.autograd.grad(losses[name],parameters,retain_graph=True,allow_unused=True)
            gradients.append([torch.zeros_like(p) if g is None else g.detach() for p,g in zip(parameters,values)])
        gathered[mode],stats[mode]=integrate_gradients(*gradients)
    (sum(losses.values())/3).backward()
    if method=='conflict':
        for mode,parameters in groups.items():
            for p,g in zip(parameters,gathered[mode]):p.grad=g/3
    return stats


def student_checkpoint(student: EdgeStudent,config: dict,epoch: int,metadata: dict) -> dict:
    return dict(model={k:v.detach().cpu().clone() for k,v in student.state_dict().items()},
                config=config,epoch=epoch,direct_supervised=metadata)


@torch.no_grad()
def evaluate(student: EdgeStudent,tensors: tuple[torch.Tensor,...],rows: list[dict],batch_size: int=32) -> dict:
    student.eval();audio,video,labels=tensors
    logits={name:[] for name in MODES}
    for start in range(0,len(audio),batch_size):
        a,v=student.features(audio[start:start+batch_size],video[start:start+batch_size])
        for name,mask in MODES.items():
            valid=torch.tensor(mask,device=a.device).float().expand(len(a),-1)
            logits[name].append(student.fusion(a,v,valid).cpu())
    y=labels.cpu().tolist();prob={name:torch.cat(z).softmax(1).numpy() for name,z in logits.items()}
    return dict(results={name:probability_metrics(y,p) for name,p in prob.items()},
        clips=[dict(id=row['id'],label=y[i],actor=actor_id(row['id']),
                    probabilities={name:p[i].tolist() for name,p in prob.items()}) for i,row in enumerate(rows)])


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','checkpoint','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--method',choices=('joint','aux','conflict'),required=True)
    parser.add_argument('--seed',type=int,default=7);parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--batch-size',type=int,default=32);parser.add_argument('--device',default='cuda')
    parser.add_argument('--audio-width',choices=('original','wide32_64'),default='original')
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<1:parser.error('Positive budget required')
    set_seed(args.seed);torch.set_num_threads(4)
    training=DirectCache(args.cache,'training');validation=DirectCache(args.cache,'validation')
    if {actor_id(r['id']) for r in training.rows}&{actor_id(r['id']) for r in validation.rows}:
        raise ValueError('Actor leakage')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('accuracy_adaptation'):raise ValueError('Initialize FP32 training from original checkpoint, not corrected int8 AP')
    student=EdgeStudent(ck['config'].get('variant','tiny')).to(args.device)
    student.load_state_dict(ck['model'],strict=True)
    if args.audio_width=='wide32_64':student.encoders.audio=widen_audio(student.encoders.audio)
    aux=AuxiliaryHeads().to(args.device)
    optimizer=torch.optim.AdamW([
        dict(params=student.encoders.audio.parameters(),lr=1e-4),
        dict(params=student.encoders.face.parameters(),lr=1e-5),
        dict(params=student.fusion.parameters(),lr=5e-5),dict(params=aux.parameters(),lr=1e-3)],weight_decay=.005)
    output=new_directory(args.output);train=training.tensors(args.device);val=validation.tensors(args.device)
    training.close();validation.close()
    config={**ck['config'],'direct_method':args.method,'direct_seed':args.seed,'teacher_training_only':False,'audio_width':args.audio_width}
    metadata=dict(checkpoint_sha256=sha256(args.checkpoint),index_sha256=sha256(args.cache/'index.json'),
        source_sha256=sha256(Path(__file__)),method=args.method,seed=args.seed,audio_width=args.audio_width,teacher_logits_opened=False,
        testing_accessed=False,bn_statistics='frozen',modality_mask_location='after encoders',
        selection='FP32 validation diagnostics; deployment selection requires real quantized evaluation',
        software=dict(torch=torch.__version__,numpy=np.__version__))
    write_json(output/'config.json',dict(**metadata,config=config))
    baseline=evaluate(student,val,validation.rows);write_json(output/'epoch-00-validation.json',baseline)
    best=(baseline['results']['both']['macro_f1'],baseline['results']['both']['accuracy']);best_epoch=0
    torch.save(student_checkpoint(student,config,0,metadata),output/'best.pth')
    torch.save(student_checkpoint(student,config,0,metadata),output/'epoch-00.pth')
    generator=torch.Generator(device=args.device).manual_seed(args.seed);history=[];started=time.monotonic()
    for epoch in range(1,args.epochs+1):
        student.train();aux.train()
        for layer in student.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
        loss_sum=0.;cosines={'audio':[],'video':[]}
        for ids in torch.randperm(len(training),device=args.device,generator=generator).split(args.batch_size):
            a=train[0][ids].clone();v=train[1][ids].clone();y=train[2][ids]
            flip=torch.rand(len(ids),device=args.device)<.5;v[flip]=v[flip].flip(-1)
            v=(v+torch.randn(len(ids),1,1,1,1,device=args.device)*.03).clamp(0,1)
            a=(a+torch.randn_like(a)*.01).clamp(-1,1)
            optimizer.zero_grad(set_to_none=True);losses=objectives(student,aux,a,v,y)
            if any(not torch.isfinite(value) for value in losses.values()):raise RuntimeError('Nonfinite loss')
            stats=backward_objectives(student,losses,args.method)
            nn.utils.clip_grad_norm_(list(student.parameters())+list(aux.parameters()),5.,error_if_nonfinite=True)
            optimizer.step();loss_sum+=float(losses['both'].detach())*len(ids)
            for name in stats:cosines[name].append(stats[name]['cosine'])
        report=evaluate(student,val,validation.rows);metric=report['results']['both'];key=(metric['macro_f1'],metric['accuracy'])
        if key>best:
            best=key;best_epoch=epoch;torch.save(student_checkpoint(student,config,epoch,metadata),output/'best.pth')
        if epoch in (2,4,8,args.epochs):
            torch.save(student_checkpoint(student,config,epoch,metadata),output/f'epoch-{epoch:02d}.pth')
            write_json(output/f'epoch-{epoch:02d}-validation.json',report)
        row=dict(epoch=epoch,seconds=time.monotonic()-started,loss=loss_sum/len(training),
            validation={m:{k:r[k] for k in ('accuracy','macro_f1')} for m,r in report['results'].items()},
            gradient_cosine={m:dict(mean=float(np.mean(x)),negative_fraction=float(np.mean(np.array(x)<0))) for m,x in cosines.items() if x})
        history.append(row);write_json(output/'history.json',history)
        write_json(output/'state.json',dict(stage='training',epoch=epoch,best_epoch=best_epoch))
        print('SUPERVISED_EPOCH',args.method,args.seed,row,flush=True)
    selected=torch.load(output/'best.pth',map_location=args.device,weights_only=False)
    student.load_state_dict(selected['model'],strict=True);report=evaluate(student,val,validation.rows)
    write_json(output/'selected-validation.json',report)
    write_json(output/'report.json',dict(**metadata,stage='complete',selected_epoch=best_epoch,
        results=report['results'],deployed=False,board_verified=False,fp32_selection_only=True,
        checkpoint_sha256_selected=sha256(output/'best.pth')))
    write_json(output/'state.json',dict(stage='complete',best_epoch=best_epoch))
    print('SUPERVISED_COMPLETE',args.method,args.seed,best_epoch,report['results']['both']['accuracy'],flush=True)


if __name__=='__main__':main()
