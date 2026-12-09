"""Summarize four completed P40 last-checkpoint development runs with the original rule."""
import argparse
import json
from pathlib import Path
from proposal_p3_utils import admission, aggregate

def summarize(root):
    root=Path(root);data={};summaries={}
    for seed in (19,1):
        data[str(seed)]={}
        for arm,key in [('C','F1'),('G','T1')]:
            run=root/f'{arm}_s{seed}'
            complete=json.loads((run/'complete.json').read_text())
            if complete.get('epochs')!=130 or complete.get('exit_code')!=0 or not complete.get('last_final_model_equal') or not complete.get('final_reload_equal'):
                raise ValueError(f'incomplete or unverified endpoint: {run}')
            manifest=json.loads((run/'manifest.json').read_text())
            config=manifest['config']
            if config['arm']!=arm or config['seed']!=seed or config['epochs']!=130:
                raise ValueError(f'run identity mismatch: {run}')
            rows=json.loads((run/'evaluation.json').read_text())
            if len(rows)!=522 or [r['image'] for r in rows]!=manifest['audit']:
                raise ValueError(f'development cohort mismatch: {run}')
            data[str(seed)][key]=rows;summaries[f'{arm}_s{seed}']=aggregate(rows)
        c=json.loads((root/f'C_s{seed}'/'manifest.json').read_text())
        g=json.loads((root/f'G_s{seed}'/'manifest.json').read_text())
        for key in ('fit','audit','cohort_sha256','weights_sha256','input_sha256'):
            if c[key]!=g[key]:raise ValueError(f'paired provenance mismatch: {key}')
    return dict(experiment='P40',data_role='reused fold1 point development',
        rule='unchanged proposal_p3_utils.admission; C mapped to F1, G to T1',
        summaries=summaries,decision=admission(data))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();result=summarize(args.root)
    Path(args.out).write_text(json.dumps(result,indent=2,allow_nan=False))
