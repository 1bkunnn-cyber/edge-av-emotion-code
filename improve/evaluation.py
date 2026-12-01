"""Per-clip predictions, calibration diagnostics and paired fusion effects."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from edge.train import metrics
from improve.data import MODES, Tokens, actor_id


def probability_metrics(labels: list[int], probabilities: np.ndarray) -> dict:
    if probabilities.shape != (len(labels), 8) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid probabilities')
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probability normalization')
    y = np.asarray(labels, dtype=int)
    prediction = probabilities.argmax(1)
    result = metrics(labels, prediction.tolist())
    cm = np.asarray(result['confusion_matrix'])
    result['per_class_recall'] = np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(8), where=cm.sum(1)>0).tolist()
    result['nll'] = float(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-12, 1)).mean())
    result['brier'] = float(((probabilities - np.eye(8)[y])**2).sum(1).mean())
    confidence = probabilities.max(1); correct = prediction == y
    bins = np.minimum((confidence*15).astype(int), 14)
    result['ece_15_bins'] = float(sum(np.mean(bins == i)*abs(correct[bins == i].mean()-confidence[bins == i].mean())
                                    for i in range(15) if np.any(bins == i)))
    return result


@torch.no_grad()
def evaluate_fusion(model: nn.Module, dataset: Tokens, device: str = 'cpu', batch_size: int = 64) -> dict:
    model.eval()
    labels: list[int] = []; logits = {mode: [] for mode in MODES}
    for a, v, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        a, v = a.to(device), v.to(device)
        for mode, mask in MODES.items():
            valid = torch.tensor(mask, device=device).float().expand(len(a), -1)
            out = model(a, v, valid)
            if not torch.isfinite(out).all():
                raise RuntimeError('Nonfinite ' + mode + ' logits')
            logits[mode].append(out.cpu())
        labels.extend(y.tolist())
    arrays = {m: torch.cat(x).numpy() for m, x in logits.items()}
    probabilities = {m: torch.from_numpy(x).softmax(1).numpy() for m, x in arrays.items()}
    predictions = {m: x.argmax(1) for m, x in probabilities.items()}
    rows = [dict(id=row['id'], actor=actor_id(row['id']), subset=dataset.subset, label=labels[i],
                 predictions={m: int(x[i]) for m, x in predictions.items()},
                 logits={m: x[i].tolist() for m, x in arrays.items()},
                 probabilities={m: x[i].tolist() for m, x in probabilities.items()}) for i, row in enumerate(dataset.rows)]
    truth = np.asarray(labels); both = predictions['both'] == truth; video = predictions['video'] == truth
    return dict(subset=dataset.subset, backend=dataset.manifest['provenance']['backend'], board_verified=False,
                results={m: probability_metrics(labels, x) for m, x in probabilities.items()}, clips=rows,
                per_actor={str(actor): {m: float(np.mean(x[[i for i, r in enumerate(rows) if r['actor'] == actor]] == truth[[i for i, r in enumerate(rows) if r['actor'] == actor]]))
                                       for m, x in predictions.items()} for actor in sorted({r['actor'] for r in rows})},
                fusion_effect=dict(video_wrong_fusion_correct=int((~video & both).sum()),
                                   video_correct_fusion_wrong=int((video & ~both).sum())))


def selection_key(report: dict) -> tuple[float, float]:
    both = report['results']['both']
    return both['macro_f1'], both['accuracy']
