"""Train a deployment student; validation selection precedes frozen test evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from edge.model import EdgeStudent


class Cached(Dataset):
    def __init__(self, path: Path, subset: str):
        self.meta = json.loads((path/'index.json').read_text())
        self.ids = [i for i, r in enumerate(self.meta['rows']) if r['subset'] == subset]
        self.audio = np.load(path/'audio.npy', mmap_mode='r')
        self.faces = np.load(path/'faces.npy', mmap_mode='r')
        self.soft = np.load(path/'teacher-train-logits.npy', mmap_mode='r')

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple:
        i = self.ids[index]
        visual = self.faces[i].astype(np.float32)
        norm = self.meta.get('visual_normalization', 'zero_one' if self.meta.get('frame_size',64)==224 else 'minus_one_one')
        if norm not in ('zero_one', 'minus_one_one'):
            raise ValueError('Unknown visual normalization protocol')
        visual = visual/255 if norm == 'zero_one' else visual/127.5-1
        return (torch.from_numpy(self.audio[i].copy()), torch.from_numpy(visual),
                self.meta['rows'][i]['label'], torch.from_numpy(self.soft[i].copy()))


def initialize_student(model: EdgeStudent, checkpoint_path: Path) -> dict:
    """Reuse all trained parameters; do not carry optimizer or validation selection."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return dict(source_variant=checkpoint.get('config', {}).get('variant'),
                sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())


def metrics(labels: list, predicted: list) -> dict:
    m = np.zeros((8, 8), np.int64)
    np.add.at(m, (labels, predicted), 1)
    support = m.sum(1); denom = support + m.sum(0)
    recall = np.divide(m.diagonal(), support, out=np.zeros(8), where=support>0)
    f1 = np.divide(2*m.diagonal(), denom, out=np.zeros(8), where=denom>0)
    return dict(samples=int(m.sum()), accuracy=float(m.trace()/m.sum()), macro_f1=float(f1.mean()),
                balanced_accuracy=float(recall[support>0].mean()), confusion_matrix=m.tolist())


@torch.no_grad()
def evaluate(model: EdgeStudent, loader: DataLoader, device: str, modes: tuple = ('both',)) -> dict:
    model.eval()
    result = {}
    for mode in modes:
        labels, predictions = [], []
        for a, v, y, _ in loader:
            a, v = a.to(device), v.to(device)
            valid = torch.ones(len(a), 2, device=device)
            if mode == 'audio':
                v.zero_(); valid[:, 1] = 0
            elif mode == 'video':
                a.zero_(); valid[:, 0] = 0
            x = model(a, v, valid)
            labels.extend(y.tolist()); predictions.extend(x.argmax(1).cpu().tolist())
        result[mode] = metrics(labels, predictions)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--variant',choices=['tiny','efficient','efficient112'],default='tiny')
    p.add_argument('--pretrain',type=Path)
    p.add_argument('--initialize-student',type=Path)
    p.add_argument('--skip-test',action='store_true',help='Leave test actors unread during probes and validation selection')
    p.add_argument('--learning-rate',type=float,default=.001)
    args = p.parse_args()
    if args.pretrain and args.initialize_student:
        p.error('Choose author pretraining or student initialization, not both')
    if args.output.exists():
        raise FileExistsError('Use a new run directory')
    args.output.mkdir(parents=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    model = EdgeStudent(args.variant).to(args.device)
    transferred = []
    initialized = initialize_student(model, args.initialize_student) if args.initialize_student else None
    if args.pretrain:
        state=torch.load(args.pretrain,map_location='cpu',weights_only=False)['state_dict']
        target=model.encoders.face.state_dict()
        weights={k:state['visual_model.'+k] for k,v in target.items()
                 if 'visual_model.'+k in state and state['visual_model.'+k].shape==v.shape}
        model.encoders.face.load_state_dict(weights,strict=False)
        transferred=list(weights)
    if args.pretrain:
        face_ids={id(p) for p in model.encoders.face.parameters()}
        groups=[dict(params=model.encoders.face.parameters(),lr=args.learning_rate*.1),
                dict(params=[p for p in model.parameters() if id(p) not in face_ids],lr=args.learning_rate)]
    else:
        groups=model.parameters()
    optimizer = torch.optim.AdamW(groups, lr=args.learning_rate, weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-5)
    training = DataLoader(Cached(args.cache, 'training'), batch_size=args.batch_size, shuffle=True, num_workers=2)
    validation = DataLoader(Cached(args.cache, 'validation'), batch_size=64, num_workers=2)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(parameters=sum(p.numel() for p in model.parameters()), teacher_training_only=True,
                  pretrained_face_keys=transferred,student_initialization=initialized,
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob('*.py')})
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    best = -1.; history=[]; started=time.monotonic()
    try:
        for epoch in range(1, args.epochs+1):
            model.train(); total=0.
            for a, v, y, soft in training:
                a,v,y,soft = [x.to(args.device) for x in [a,v,y,soft]]
                flip = torch.rand(len(a), device=args.device)<.5
                v[flip] = v[flip].flip(-1)
                v = (v + torch.randn(len(a),1,1,1,1,device=args.device)*.05).clamp(-1,1)
                a = (a + torch.randn_like(a)*.015).clamp(-1,1)
                valid=torch.ones(len(a),2,device=args.device)
                chance=torch.rand(len(a),device=args.device)
                valid[chance<.15,0]=0; valid[(chance>=.15)&(chance<.3),1]=0
                a=a*valid[:,0,None,None,None]; v=v*valid[:,1,None,None,None,None]
                optimizer.zero_grad(set_to_none=True)
                logits=model(a,v,valid)
                ce=F.cross_entropy(logits,y,label_smoothing=.05)
                both=valid.sum(1)==2
                kd=F.kl_div((logits[both]/2).log_softmax(1),(soft[both]/2).softmax(1),reduction='batchmean')*4 if both.any() else ce*0
                loss=.65*ce+.35*kd
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); optimizer.step()
                total+=loss.item()*len(a)
            scores=evaluate(model,validation,args.device)['both']; scheduler.step()
            row=dict(epoch=epoch,loss=total/len(training.dataset),seconds=time.monotonic()-started,**scores)
            history.append(row); print(json.dumps(row),flush=True)
            ck=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,config=config,
                    best_accuracy=max(best,scores['accuracy']))
            temp=args.output/'last.tmp'; torch.save(ck,temp); temp.replace(args.output/'last.pth')
            if scores['accuracy']>best:
                best=scores['accuracy']; torch.save(ck,args.output/'best.pth')
            (args.output/'history.json').write_text(json.dumps(history,indent=2))
            (args.output/'state.json').write_text(json.dumps(dict(stage='training',epoch=epoch,epochs=args.epochs,best_validation=best)))
        best_ck=torch.load(args.output/'best.pth',map_location=args.device,weights_only=False)
        model.load_state_dict(best_ck['model'])
        report=dict(checkpoint_epoch=best_ck['epoch'],best_validation=best,board_ready=False,
                    validation=evaluate(model,validation,args.device,('both','audio','video')),
                    testing_performed=not args.skip_test,
                    testing=None if args.skip_test else evaluate(model,DataLoader(Cached(args.cache,'testing'),batch_size=64),args.device,('both','audio','video')))
        (args.output/'evaluation.json').write_text(json.dumps(report,indent=2))
        (args.output/'state.json').write_text(json.dumps(dict(stage='complete',epochs=args.epochs,best_validation=best)))
    except Exception as exc:
        (args.output/'state.json').write_text(json.dumps(dict(stage='failed',error=str(exc))))
        raise


if __name__ == '__main__':
    main()
