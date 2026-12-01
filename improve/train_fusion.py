"""E1: adapt existing C-compatible AP weights to frozen C-simulator tokens."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from edge.model import EdgeStudent
from improve.data import MODES, Tokens, new_directory, sha256, training_pair, write_json
from improve.evaluation import evaluate_fusion, selection_key


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def configure_parameters(model: torch.nn.Module, adapt: str) -> list[torch.nn.Parameter]:
    if adapt not in ('classifier', 'fusion'):
        raise ValueError('Unknown adaptation')
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(adapt == 'fusion' or name.startswith('classifier.'))
    return [x for x in model.parameters() if x.requires_grad]


def train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.single_weight < 0:
        raise ValueError('Invalid training hyperparameters')
    set_seed(args.seed); torch.set_num_threads(2)
    train_set = Tokens(args.tokens, 'training'); validation = Tokens(args.tokens, 'validation')
    training_pair(train_set, validation, smoke_test=args.smoke_test)
    checkpoint_sha = sha256(args.checkpoint)
    if checkpoint_sha != train_set.manifest['provenance']['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from token source')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if ck.get('accuracy_adaptation'):
        raise ValueError('Use the original frozen baseline for each controlled run')
    student = EdgeStudent(ck['config'].get('variant', 'tiny'))
    student.load_state_dict(ck['model'], strict=True)
    fusion = student.fusion.to(args.device)
    params = configure_parameters(fusion, args.adapt)
    output = new_directory(args.output)
    initial = evaluate_fusion(fusion, validation, args.device)
    write_json(output/'baseline-validation.json', initial)
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=.005)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    best_key = selection_key(initial); best_epoch = 0; stale = 0; history: list[dict] = []
    best_weights = copy.deepcopy(fusion.state_dict())
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(output/'state.json', dict(stage='training', epoch=0, testing_accessed=False))
    try:
        for epoch in range(1, args.epochs+1):
            fusion.train(); total = 0.
            for a, v, y in loader:
                a, v, y = a.to(args.device), v.to(args.device), y.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=args.device)
                for mode, mask in MODES.items():
                    weight = 1. if mode == 'both' else args.single_weight
                    if not weight:
                        continue
                    valid = torch.tensor(mask, device=args.device).float().expand(len(a), -1)
                    loss = loss + weight*F.cross_entropy(fusion(a, v, valid), y, label_smoothing=.05)
                loss = loss/(1+2*args.single_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
                optimizer.step(); total += float(loss.detach())*len(a)
            report = evaluate_fusion(fusion, validation, args.device)
            key = selection_key(report)
            row = dict(epoch=epoch, loss=total/len(train_set),
                       validation={m: {k: report['results'][m][k] for k in ('accuracy', 'macro_f1')} for m in MODES})
            history.append(row); print(row, flush=True)
            if key > best_key:
                best_key, best_epoch, stale = key, epoch, 0
                best_weights = copy.deepcopy(fusion.state_dict())
            else:
                stale += 1
            write_json(output/'history.json', history)
            write_json(output/'state.json', dict(stage='training', epoch=epoch, best_epoch=best_epoch, testing_accessed=False))
            if stale >= args.patience:
                break
        fusion.load_state_dict(best_weights, strict=True)
        selected = evaluate_fusion(fusion, validation, args.device)
        if selection_key(selected) != best_key:
            raise RuntimeError('Strict reload changed selected validation metrics')
        # Complete original student format lets existing AP/C tooling load this artifact.
        student.fusion = fusion.cpu()
        state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        for name, value in ck['model'].items():
            if name.startswith('encoders.') and not torch.equal(value.cpu(), state[name]):
                raise RuntimeError('Frozen encoder changed: ' + name)
        metadata = dict(schema=1, baseline_checkpoint_sha256=checkpoint_sha,
                        encoder_sha256=train_set.manifest['provenance']['encoder_sha256'],
                        token_manifest_sha256=sha256(args.tokens/'manifest.json'), config=config,
                        selected_epoch=best_epoch, selection='validation both macro_f1 then accuracy',
                        testing_accessed=False, synthetic_smoke=args.smoke_test,
                        software=dict(torch=torch.__version__,numpy=np.__version__),
                        source_sha256={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
                        cnn_weights_unchanged=True, board_verified=False, improved_over_baseline=best_epoch>0)
        torch.save(dict(model=state, config=ck['config'], epoch=best_epoch, accuracy_adaptation=metadata), output/'best.pth')
        write_json(output/'selected-validation.json', selected)
        result = dict(**metadata, baseline=initial['results'], selected=selected['results'],
                      checkpoint_sha256=sha256(output/'best.pth'), stage='complete')
        write_json(output/'report.json', result)
        write_json(output/'state.json', dict(stage='complete', best_epoch=best_epoch, testing_accessed=False))
        return result
    except Exception as exc:
        write_json(output/'state.json', dict(stage='failed', error=str(exc), testing_accessed=False))
        raise


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokens', 'checkpoint', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--adapt', choices=('classifier', 'fusion'), default='classifier')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--single-weight', type=float, default=.25)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--device', default='cpu')
    p.add_argument('--smoke-test', action='store_true', help='Synthetic tokens only for software checks; never deploy')
    return p


if __name__ == '__main__':
    result = train(parser().parse_args())
    print('ADAPTATION_COMPLETE', result['selected_epoch'], 'improved=', result['improved_over_baseline'])
