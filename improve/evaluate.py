"""Evaluate a frozen candidate; testing requires an explicit unlock."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from edge.model import EdgeStudent
from improve.data import Tokens, new_directory, sha256, write_json
from improve.evaluation import evaluate_fusion


def load_fusion(checkpoint: Path, tokens: Tokens) -> tuple[EdgeStudent, dict]:
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck.get('probe_only'):
        raise ValueError('Probe weights are not a fusion checkpoint')
    adaptation = ck.get('accuracy_adaptation', {})
    expected = adaptation.get('baseline_checkpoint_sha256', sha256(checkpoint))
    if expected != tokens.manifest['provenance']['checkpoint_sha256']:
        raise ValueError('Candidate and token baseline mismatch')
    if adaptation and adaptation['encoder_sha256'] != tokens.manifest['provenance']['encoder_sha256']:
        raise ValueError('Candidate and token encoder mismatch')
    model = EdgeStudent(ck['config'].get('variant','tiny')).eval()
    model.load_state_dict(ck['model'],strict=True)
    return model, adaptation


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','tokens','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--subset',choices=('training','validation','testing'),default='validation')
    p.add_argument('--unlock-frozen-test',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    dataset=Tokens(args.tokens,args.subset,allow_test=args.unlock_frozen_test)
    model,adaptation=load_fusion(args.checkpoint,dataset)
    if args.subset=='testing' and (not adaptation or adaptation.get('synthetic_smoke')):
        raise ValueError('Freeze a real adapted candidate before testing')
    result=evaluate_fusion(model.fusion,dataset)
    result.update(checkpoint_sha256=sha256(args.checkpoint),token_manifest_sha256=sha256(args.tokens/'manifest.json'),
                  testing_accessed=args.subset=='testing',synthetic_smoke=bool(adaptation.get('synthetic_smoke')))
    output=new_directory(args.output);write_json(output/'report.json',result)
    print('EVALUATION_COMPLETE',args.subset,{m:r['accuracy'] for m,r in result['results'].items()})


if __name__=='__main__':main()
