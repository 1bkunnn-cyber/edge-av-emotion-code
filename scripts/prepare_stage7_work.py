"""Prepare local Stage7 inputs from user-owned caches; no download or synthetic data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output must not exist')
    for name in ('index.json','audio.npy','faces.npy','provenance.json'):
        if not (a.cache/name).is_file():p.error(f'Missing cache input: {name}')
    if not a.checkpoint.is_file():p.error('Checkpoint does not exist')
    meta=json.loads((a.cache/'index.json').read_text(encoding='utf-8'))
    rows=meta['rows']
    if len(rows)!=1175 or sum(r['subset']=='training' for r in rows)!=936 or sum(r['subset']=='validation' for r in rows)!=239:
        p.error('Archived protocol requires exactly 936 training / 239 validation rows')
    def actors(subset):return {int(r['id'].split('-')[-1]) for r in rows if r['subset']==subset}
    if actors('training')&actors('validation'):p.error('Actor leakage')
    if meta.get('visual_normalization')!='zero_one':p.error('Expected zero_one normalization')
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    a.output.mkdir(parents=True)
    shutil.copytree(a.cache,a.output/'cache',ignore=shutil.ignore_patterns('teacher*','*logits*'))
    shutil.copyfile(a.checkpoint,a.output/'init.pth')
    protocol=dict(methods=['joint','aux','ogm_ge','pmr'],seeds=[7,17,27],epochs=100,batch_size=32,
                  source_checkpoint_sha256=digest,learning_rates=dict(audio=.0001,video=.00001,head=.001),
                  optimizer='AdamW',weight_decay=.005,schedule='cosine to 5% initial LR',
                  loss='plain CE; aux=(CE+.5CEa+.5CEv)/2',ogm_alpha=.8,
                  pmr=dict(alpha=1.,mu=.01,old_prototype_momentum=.8,stratified_training_subset_fraction=.1,per_epochs=20),
                  frozen_bn_running_stats=True,teacher_logits_opened=False,testing_accessed=False)
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    print('Prepared local Stage7 work directory:',a.output)

if __name__=='__main__':main()
