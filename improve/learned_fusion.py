"""Controlled concat / low-rank interaction / cross-gate fusion exploration."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from edge.model import EdgeStudent
from improve.data import Tokens, new_directory, sha256, training_pair, write_json
from improve.evaluation import evaluate_fusion, probability_metrics
from improve.independent_heads import temporal_features
from improve.train_fusion import set_seed


class LearnedFusion(nn.Module):
    def __init__(self, family: str, audio: torch.Tensor, video: torch.Tensor, features: str = 'stats'):
        super().__init__()
        if family not in ('concat', 'bilinear16', 'crossgate16'):
            raise ValueError('Unknown learned fusion')
        if features not in ('stats','flatten'):
            raise ValueError('Unknown token representation')
        self.family = family; self.features = features
        dimensions = []
        for name, value in (('audio',audio),('video',video)):
            encoded = self.encode(value)
            dimensions.append(encoded.shape[1])
            self.register_buffer(name+'_center', encoded.mean(0))
            self.register_buffer(name+'_scale', encoded.std(0,unbiased=False).clamp_min(.05))
        self.dropout = nn.Dropout(.2)
        aw,vw = dimensions if family == 'concat' else (16,16)
        self.ap = nn.Identity() if family == 'concat' else nn.Linear(dimensions[0],16)
        self.vp = nn.Identity() if family == 'concat' else nn.Linear(dimensions[1],16)
        self.audio_aux = nn.Linear(aw,8); self.video_aux = nn.Linear(vw,8)
        if family == 'crossgate16':
            self.ag = nn.Linear(16,16); self.vg = nn.Linear(16,16)
        self.joint = nn.Linear(48 if family == 'bilinear16' else aw+vw,8)

    def encode(self, value: torch.Tensor) -> torch.Tensor:
        if self.features == 'flatten':
            if value.ndim != 3 or value.shape[-1] != 64 or not torch.isfinite(value).all():
                raise ValueError('Expected finite token sequence')
            return value.flatten(1)
        return temporal_features(value,True)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> tuple[torch.Tensor,...]:
        a = (self.encode(audio)-self.audio_center)/self.audio_scale
        v = (self.encode(video)-self.video_center)/self.video_scale
        if self.family != 'concat':
            a = self.ap(a).tanh(); v = self.vp(v).tanh()
        a = self.dropout(a); v = self.dropout(v)
        if self.family == 'bilinear16':
            joint = torch.cat((a,v,a*v),1)
        elif self.family == 'crossgate16':
            joint = torch.cat((a*self.vg(v).sigmoid(),v*self.ag(a).sigmoid()),1)
        else:
            joint = torch.cat((a,v),1)
        return self.joint(joint), self.audio_aux(a), self.video_aux(v)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('tokens','checkpoint','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--features',choices=('stats','flatten'),default='stats')
    args=parser.parse_args();torch.set_num_threads(2)
    train=Tokens(args.tokens,'training');val=Tokens(args.tokens,'validation');training_pair(train,val)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    meta=ck.get('accuracy_adaptation',{})
    if (meta.get('baseline_checkpoint_sha256')!=train.manifest['provenance']['checkpoint_sha256'] or
            not meta.get('cnn_weights_unchanged') or meta.get('synthetic_smoke')):
        raise ValueError('Expected verified calibrated checkpoint and real frozen features')
    output=new_directory(args.output)
    student=EdgeStudent(ck['config'].get('variant','tiny')).eval();student.load_state_dict(ck['model'],strict=True)
    baseline=evaluate_fusion(student.fusion,val);write_json(output/'baseline-validation.json',baseline)
    bp=np.array([r['probabilities']['both'] for r in baseline['clips']],dtype=np.float32)
    ta=torch.from_numpy(np.array(train.audio[train.indices]));tv=torch.from_numpy(np.array(train.video[train.indices]))
    va=torch.from_numpy(np.array(val.audio[val.indices]));vv=torch.from_numpy(np.array(val.video[val.indices]))
    ty=torch.tensor([r['label'] for r in train.rows]);vy=[r['label'] for r in val.rows]
    seeds=(7,17,27);results={};trials=[]
    for family in ('concat','bilinear16','crossgate16'):
        predictions={};results[family]={}
        for seed in seeds:
            set_seed(seed);model=LearnedFusion(family,ta,tv,args.features)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            generator=torch.Generator().manual_seed(seed)
            best=(-1.,-1.);weights=None;best_epoch=0;stale=0;history=[]
            folder=output/f'{family}-{seed}';folder.mkdir()
            for epoch in range(1,101):
                model.train();loss_sum=0.
                for ids in torch.randperm(len(ta),generator=generator).split(64):
                    optimizer.zero_grad(set_to_none=True);z,a,v=model(ta[ids],tv[ids])
                    loss=(F.cross_entropy(z,ty[ids],label_smoothing=.05)+
                          .25*F.cross_entropy(a,ty[ids],label_smoothing=.05)+
                          .25*F.cross_entropy(v,ty[ids],label_smoothing=.05))/1.5
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite fusion loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    optimizer.step();loss_sum+=float(loss.detach())*len(ids)
                model.eval()
                with torch.no_grad():prob=model(va,vv)[0].softmax(1).numpy()
                metric=probability_metrics(vy,prob);key=(metric['macro_f1'],metric['accuracy'])
                if key>best:
                    best=key;weights=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
                else:stale+=1
                history.append(dict(epoch=epoch,loss=loss_sum/len(ta),metrics=metric))
                if stale>=20:break
            model.load_state_dict(weights,strict=True);model.eval()
            with torch.no_grad():prob=model(va,vv)[0].softmax(1).numpy()
            metric=probability_metrics(vy,prob)
            if (metric['macro_f1'],metric['accuracy'])!=best:raise RuntimeError('Reload mismatch')
            predictions[seed]=prob
            torch.save(dict(model=model.state_dict(),family=family,seed=seed,features=args.features),folder/'best.pth')
            write_json(folder/'history.json',history)
            report=dict(metrics=metric,selected_epoch=best_epoch,
                parameter_bytes=sum(p.numel()*4 for p in model.parameters()),
                buffer_bytes=sum(p.numel()*4 for p in model.buffers()),
                clips=[dict(id=r['id'],label=r['label'],probabilities=prob[i].tolist()) for i,r in enumerate(val.rows)])
            write_json(folder/'validation.json',report);results[family][str(seed)]={k:v for k,v in report.items() if k!='clips'}
            print('LEARNED_COMPLETE',family,seed,best_epoch,metric['accuracy'],metric['macro_f1'],flush=True)
        for weight in (0.,.25,.5,.75,1.):
            per_seed={str(seed):probability_metrics(vy,weight*bp+(1-weight)*predictions[seed]) for seed in seeds}
            trials.append(dict(family=family,baseline_weight=weight,per_seed=per_seed,
                mean_accuracy=float(np.mean([m['accuracy'] for m in per_seed.values()])),
                mean_macro_f1=float(np.mean([m['macro_f1'] for m in per_seed.values()]))))
    selected=max(trials,key=lambda r:(r['mean_macro_f1'],r['mean_accuracy']))
    b=baseline['results']['both']
    safe=all(m['accuracy']>=b['accuracy'] and m['macro_f1']>=b['macro_f1'] for m in selected['per_seed'].values())
    report=dict(stage='complete',features=args.features,results=results,selected=selected,baseline=b,
        candidate_eligible=safe and selected['mean_macro_f1']>b['macro_f1'],
        fixed_deployment_seed=7,single_modes='unchanged v36',testing_accessed=False,board_verified=False,
        candidate_firmware_installed=False,backend=train.manifest['provenance']['backend'],
        checkpoint_sha256=sha256(args.checkpoint),token_manifest_sha256=sha256(args.tokens/'manifest.json'),
        source_sha256=sha256(Path(__file__)),software=dict(torch=torch.__version__,numpy=np.__version__))
    write_json(output/'trials.json',trials);write_json(output/'report.json',report)
    print('LEARNED_FUSION_COMPLETE',selected['family'],selected['mean_accuracy'],selected['mean_macro_f1'],report['candidate_eligible'],flush=True)


if __name__=='__main__':main()
