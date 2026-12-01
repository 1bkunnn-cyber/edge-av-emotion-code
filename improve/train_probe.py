"""E0: independently supervised linear probe on each frozen modality."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from improve.data import Tokens, new_directory, sha256, training_pair, write_json
from improve.evaluation import probability_metrics
from improve.train_fusion import set_seed


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataset: Tokens, modality: str, device: str) -> dict:
    model.eval(); labels = []; probabilities = []
    for a, v, y in DataLoader(dataset, batch_size=64):
        features = a if modality == 'audio' else v
        probabilities.append(model(features.to(device).mean(1)).softmax(1).cpu().numpy())
        labels.extend(y.tolist())
    probs = np.concatenate(probabilities)
    return dict(metrics=probability_metrics(labels, probs),
                clips=[dict(id=r['id'],label=labels[i],probabilities=probs[i].tolist()) for i,r in enumerate(dataset.rows)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokens', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--modality', choices=('audio', 'video'), required=True)
    p.add_argument('--epochs', type=int, default=60); p.add_argument('--seed', type=int, default=7)
    p.add_argument('--learning-rate', type=float, default=.003); p.add_argument('--device', default='cpu')
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        p.error('Invalid training hyperparameters')
    set_seed(args.seed); torch.set_num_threads(2)
    training = Tokens(args.tokens, 'training'); validation = Tokens(args.tokens, 'validation')
    training_pair(training, validation, smoke_test=args.smoke_test)
    output = new_directory(args.output)
    model = torch.nn.Linear(64,8).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_key = (-1., -1.); weights = None; best_epoch = 0; history = []
    for epoch in range(1, args.epochs+1):
        model.train(); loss_sum = 0.
        for a,v,y in DataLoader(training,batch_size=32,shuffle=True):
            x = (a if args.modality=='audio' else v).to(args.device).mean(1); y=y.to(args.device)
            optimizer.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite probe loss')
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach())*len(a)
        report=evaluate(model,validation,args.modality,args.device); m=report['metrics']
        key=(m['macro_f1'],m['accuracy'])
        if key>best_key:best_key=key;weights=copy.deepcopy(model.state_dict());best_epoch=epoch
        history.append(dict(epoch=epoch,loss=loss_sum/len(training),accuracy=m['accuracy'],macro_f1=m['macro_f1']))
    model.load_state_dict(weights,strict=True)
    torch.save(dict(model=model.cpu().state_dict(),modality=args.modality,probe_only=True),output/'probe.pth')
    write_json(output/'validation.json',evaluate(model.to(args.device),validation,args.modality,args.device))
    write_json(output/'history.json',history)
    write_json(output/'report.json',dict(stage='complete',probe_only=True,deployable=False,
               modality=args.modality,seed=args.seed,selected_epoch=best_epoch,testing_accessed=False,
               synthetic_smoke=args.smoke_test,token_manifest_sha256=sha256(args.tokens/'manifest.json')))
    print('PROBE_COMPLETE',args.modality,best_epoch)


if __name__=='__main__':main()
