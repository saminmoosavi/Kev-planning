"""Prepare new v2 server configs only; no KEV loading or training."""
import argparse
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--init-from',help='Absolute local KEV adapter path; otherwise read --reference-config')
    ap.add_argument('--reference-config',default='../kev-potential-integration/configs/potential/integration.yaml')
    a=ap.parse_args()
    checkpoint=a.init_from
    if checkpoint is None:
        path=Path(a.reference_config);text=path.read_text()
        try:reference=json.loads(text)
        except json.JSONDecodeError:
            import yaml
            reference=yaml.safe_load(text)
        checkpoint=reference['init_from']
    for name in ('full','smoke'):
        source=Path(f'configs/potential/{name}-v2-4gpu.yaml')
        target=source.with_name(f'{name}-v2-4gpu-server.yaml')
        if target.exists():raise FileExistsError(f'{target} exists; inspect it rather than overwriting')
        c=json.loads(source.read_text());c['init_from']=checkpoint
        target.write_text(json.dumps(c,indent=2)+'\n');print(target)


if __name__=='__main__':main()
