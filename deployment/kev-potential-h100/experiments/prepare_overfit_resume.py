#!/usr/bin/env python3
"""Prepare an updated overfit config from a trusted existing checkpoint.

Preserves server-specific checkpoint/data paths and original training settings.
Does not load KEV, change the checkpoint, or start training.
"""
import argparse
import json
from pathlib import Path
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='potential-runs/overfit/last')
    ap.add_argument('--config', default='configs/potential/overfit-resume.yaml')
    ap.add_argument('--output', default='potential-runs/overfit-fast')
    a = ap.parse_args()
    saved = torch.load(Path(a.checkpoint)/'training.pt', map_location='cpu', weights_only=False)
    c = saved['config']
    if c.get('experiment') != 'overfit' or c.get('train_problems') != 10:
        raise ValueError('Expected an existing ten-problem overfit checkpoint')
    if saved['progress']['epoch'] >= c['train']['epochs']:
        raise ValueError('The checkpoint already completed all configured epochs')
    c['output'] = a.output
    c['train'].update(accum=1, evaluation_split='train', eval_every_epochs=5,
                      checkpoint_every_epochs=10)
    path = Path(a.config)
    if path.exists():
        raise FileExistsError(f'{path} already exists; choose a new --config path')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(c, indent=2)+'\n')
    print(json.dumps(dict(config=str(path), completed_epochs=saved['progress']['epoch'],
                          resume_from=a.checkpoint, output=a.output), indent=2))


if __name__ == '__main__':
    main()
