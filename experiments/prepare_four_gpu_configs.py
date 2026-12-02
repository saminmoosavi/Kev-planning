#!/usr/bin/env python3
"""Derive four-GPU and benchmark configs from existing server configs.

Preserves original pretrained checkpoint location from integration.yaml unless
--init-from is explicitly supplied. Does not read overfit weights or launch KEV.
"""
import argparse
import copy
import json
from pathlib import Path


def read(path):
    text=path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(text)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config-dir',default='configs/potential')
    ap.add_argument('--init-from')
    ap.add_argument('--force',action='store_true',help='Overwrite only previously generated server configs')
    a=ap.parse_args()
    root=Path(a.config_dir)
    initial=a.init_from or read(root/'integration.yaml')['init_from']
    outputs={}
    for name in ('pilot','full'):
        c=read(root/(name+'.yaml'))
        c['init_from']=initial
        c['distributed']={'world_size':4}
        c['output']='potential-runs/'+name+'-4gpu'
        outputs[name+'-4gpu-server.yaml']=c
    smoke=copy.deepcopy(outputs['pilot-4gpu-server.yaml'])
    smoke.update(experiment='distributed-smoke',output='potential-runs/distributed-smoke')
    outputs['distributed-smoke-server.yaml']=smoke
    for world in (1,4):
        c=copy.deepcopy(outputs['pilot-4gpu-server.yaml'])
        c['train']['epochs']=1
        c['output']=f'potential-runs/benchmark-{world}gpu'
        if world==1:
            c.pop('distributed',None)
        outputs[f'benchmark-{world}gpu-server.yaml']=c
    for name in outputs:
        if (root/name).exists() and not a.force:
            raise FileExistsError(f'{root/name} exists; use --force to regenerate server configs')
    for name,c in outputs.items():
        (root/name).write_text(json.dumps(c,indent=2)+'\n')
        print(root/name)


if __name__=='__main__':
    main()
