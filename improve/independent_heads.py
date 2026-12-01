"""E2: independently supervised heads on frozen C-simulator features."""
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
from improve.train_fusion import set_seed


def temporal_features(tokens: torch.Tensor, statistics: bool) -> torch.Tensor:
    if tokens.ndim != 3 or tokens.shape[-1] != 64 or not torch.isfinite(tokens).all():
        raise ValueError('Expected finite [batch,time,64] features')
    mean = tokens.mean(1)
    if not statistics:
        return mean
    variance = ((tokens - mean[:, None])**2).mean(1)
    # Preserve exact forward zeros, with the norm's zero subgradient at constants.
    # Evaluating sqrt(0) before a where would still backpropagate 0*inf -> NaN.
    positive = variance > 0
    safe = torch.where(positive, variance, torch.ones_like(variance))
    std = torch.where(positive, safe.sqrt(), torch.zeros_like(variance))
    return torch.cat((mean, std), 1)


class IndependentHead(nn.Module):
    def __init__(self, family: str, training: torch.Tensor):
        super().__init__()
        if family not in ('mean_linear', 'stats_linear', 'stats_mlp'):
            raise ValueError('Unknown head family')
        self.family = family
        features = temporal_features(training, family != 'mean_linear')
        self.register_buffer('center', features.mean(0))
        self.register_buffer('scale', features.std(0, unbiased=False).clamp_min(.05))
        width = features.shape[1]
        self.network = (nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 8))
                        if family == 'stats_mlp' else nn.Linear(width, 8))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        features = temporal_features(tokens, self.family != 'mean_linear')
        return self.network((features - self.center) / self.scale)


def fit_head(family: str, train: torch.Tensor, labels: torch.Tensor,
             validation: torch.Tensor, val_labels: list[int], seed: int,
             epochs: int, patience: int) -> tuple[IndependentHead, list[dict], dict, np.ndarray]:
    set_seed(seed)
    model = IndependentHead(family, train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    generator = torch.Generator().manual_seed(seed)
    best_key = (-1., -1.); best = None; stale = 0; history = []; best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train(); loss_sum = 0.
        for ids in torch.randperm(len(train), generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[ids]), labels[ids])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite independent-head loss')
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach()) * len(ids)
        model.eval()
        with torch.no_grad():
            probabilities = model(validation).softmax(1).numpy()
        metric = probability_metrics(val_labels, probabilities)
        key = (metric['macro_f1'], metric['accuracy'])
        if key > best_key:
            best_key = key; best = copy.deepcopy(model.state_dict()); stale = 0; best_epoch = epoch
        else:
            stale += 1
        history.append(dict(epoch=epoch, loss=loss_sum / len(train), metrics=metric))
        if stale >= patience:
            break
    model.load_state_dict(best, strict=True); model.eval()
    with torch.no_grad():
        probabilities = model(validation).softmax(1).numpy()
    metric = probability_metrics(val_labels, probabilities)
    if (metric['macro_f1'], metric['accuracy']) != best_key:
        raise RuntimeError('Head checkpoint reload mismatch')
    return model, history, dict(selected_epoch=best_epoch, metrics=metric), probabilities


def mixture(joint: np.ndarray, audio: np.ndarray, video: np.ndarray,
            joint_weight: float, audio_share: float) -> np.ndarray:
    if not 0 <= joint_weight <= 1 or not 0 <= audio_share <= 1:
        raise ValueError('Mixture weights outside range')
    if joint.shape != audio.shape or joint.shape != video.shape:
        raise ValueError('Mismatched probabilities')
    return joint_weight * joint + (1 - joint_weight) * (audio_share * audio + (1 - audio_share) * video)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tokens', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error('Positive training budget required')
    torch.set_num_threads(2)
    train = Tokens(args.tokens, 'training'); validation = Tokens(args.tokens, 'validation')
    training_pair(train, validation)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    adaptation = checkpoint.get('accuracy_adaptation', {})
    if (not adaptation.get('cnn_weights_unchanged') or adaptation.get('synthetic_smoke') or
            adaptation.get('baseline_checkpoint_sha256') != train.manifest['provenance']['checkpoint_sha256']):
        raise ValueError('Expected real calibrated checkpoint with matching frozen encoders')
    output = new_directory(args.output)
    student = EdgeStudent(checkpoint['config'].get('variant', 'tiny')).eval()
    student.load_state_dict(checkpoint['model'], strict=True)
    baseline = evaluate_fusion(student.fusion, validation)
    write_json(output / 'baseline-validation.json', baseline)
    original = np.array([r['probabilities']['both'] for r in baseline['clips']], dtype=np.float32)
    arrays = {mode: (torch.from_numpy(np.array(getattr(train, mode)[train.indices])),
                     torch.from_numpy(np.array(getattr(validation, mode)[validation.indices])))
              for mode in ('audio', 'video')}
    labels = torch.tensor([r['label'] for r in train.rows]); val_labels = [r['label'] for r in validation.rows]
    families = ('mean_linear', 'stats_linear', 'stats_mlp'); seeds = (7, 17, 27)
    results = {}; predictions = {}; trials = []
    for family in families:
        results[family] = {}
        for seed in seeds:
            folder = output / f'{family}-{seed}'; folder.mkdir()
            results[family][str(seed)] = {}; predictions[family, seed] = {}
            for mode, (training_array, validation_array) in arrays.items():
                model, history, report, probabilities = fit_head(family, training_array, labels,
                    validation_array, val_labels, seed, args.epochs, args.patience)
                torch.save(dict(model=model.state_dict(), family=family, mode=mode), folder / (mode + '.pth'))
                write_json(folder / (mode + '-history.json'), history)
                write_json(folder / (mode + '-validation.json'), dict(**report, clips=[dict(id=r['id'],
                    label=r['label'], probabilities=probabilities[i].tolist()) for i, r in enumerate(validation.rows)]))
                predictions[family, seed][mode] = probabilities
                results[family][str(seed)][mode] = report
                print('HEAD_COMPLETE', family, seed, mode, report['selected_epoch'], report['metrics']['accuracy'], flush=True)
        for joint_weight in (.5, .75, 1.):
            for audio_share in (0., .25, .5, .75, 1.):
                metrics = {str(seed): probability_metrics(val_labels, mixture(original,
                    predictions[family, seed]['audio'], predictions[family, seed]['video'],
                    joint_weight, audio_share)) for seed in seeds}
                trials.append(dict(family=family, joint_weight=joint_weight, audio_share=audio_share,
                    per_seed=metrics, mean_macro_f1=float(np.mean([m['macro_f1'] for m in metrics.values()])),
                    mean_accuracy=float(np.mean([m['accuracy'] for m in metrics.values()]))))
    chosen = max(trials, key=lambda r: (r['mean_macro_f1'], r['mean_accuracy']))
    b = baseline['results']
    robust_joint = all(m['accuracy'] >= b['both']['accuracy'] and m['macro_f1'] >= b['both']['macro_f1']
                       for m in chosen['per_seed'].values())
    singles_safe = all(results[chosen['family']][str(seed)][mode]['metrics']['accuracy'] >= b[mode]['accuracy'] and
                       results[chosen['family']][str(seed)][mode]['metrics']['macro_f1'] >= b[mode]['macro_f1']
                       for seed in seeds for mode in ('audio', 'video'))
    improved = chosen['mean_macro_f1'] > b['both']['macro_f1']
    report = dict(stage='complete', testing_accessed=False, board_verified=False,
        backend=train.manifest['provenance']['backend'], checkpoint_sha256=sha256(args.checkpoint),
        token_manifest_sha256=sha256(args.tokens/'manifest.json'),
        source_sha256=sha256(Path(__file__)), seeds=list(seeds), fixed_deployment_seed=7,
        software=dict(torch=torch.__version__, numpy=np.__version__), results=results,
        selected=chosen, joint_non_regression_all_seeds=robust_joint,
        single_non_regression_all_seeds=singles_safe, improved_mean_f1=improved,
        candidate_eligible=robust_joint and singles_safe and improved,
        candidate_firmware_installed=False)
    write_json(output/'trials.json', trials); write_json(output/'report.json', report)
    print('E2_COMPLETE', chosen['family'], chosen['mean_accuracy'], chosen['mean_macro_f1'], report['candidate_eligible'], flush=True)


if __name__ == '__main__':
    main()
