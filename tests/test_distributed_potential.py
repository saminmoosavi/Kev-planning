"""Actual four-process CPU tests. No pretrained imports/downloads or GPUs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]


class DistributedPotentialTests(unittest.TestCase):
    def launch(self, *args):
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
            '--nproc_per_node=4',*args],cwd=ROOT,env=env,capture_output=True,text=True,timeout=180)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)

    def test_four_rank_matches_serial_and_handles_empty_ranks(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'result.json'
            self.launch('--module','experiments.test_distributed_potential','--output',str(out))
            report=json.loads(out.read_text())
            self.assertTrue(report['acceptance_passed'])
            self.assertEqual(report['world_size'],4)
            self.assertTrue(report['serial_updates_match'])

    def test_four_rank_trainer_checkpoint_resume_and_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            c=json.loads((ROOT/'configs/potential/pilot-4gpu.yaml').read_text())
            c.update(train_problems=13,output=str(Path(d)/'run'),mock_validation_problems=5)
            c['train'].update(epochs=2,lr=.001,patience=1,min_delta=1e9)
            config=Path(d)/'config.json'
            config.write_text(json.dumps(c))
            self.launch('train_potential_distributed.py','--config',str(config),'--mock')
            out=Path(c['output'])
            rows=[json.loads(s) for s in (out/'metrics.jsonl').read_text().splitlines()]
            train=[r for r in rows if r['phase']=='train']
            self.assertEqual([r['problems'] for r in train],[8,5,8,5])
            validation=[r for r in rows if r['phase']=='validation']
            self.assertEqual(len(validation),2)
            self.assertTrue(all(r['evaluation_problems']==5 and r['evaluation_split']=='validation' for r in validation))
            for row in train:
                self.assertEqual(len(row['gpu_memory_by_rank']),4)
            expected=torch.load(out/'last/training.pt',map_location='cpu',weights_only=False)
            best=torch.load(out/'best/training.pt',map_location='cpu',weights_only=False)
            self.assertEqual(best['progress']['epoch'],1)
            meta=torch.load(out/'best/distributed.pt',map_location='cpu',weights_only=False)
            self.assertEqual(meta['world_size'],4)
            self.assertEqual(len(meta['rank_rng']),4)
            self.launch('train_potential_distributed.py','--config',str(config),'--mock','--resume',str(out/'best'))
            resumed=torch.load(out/'last/training.pt',map_location='cpu',weights_only=False)
            self.assertEqual(resumed['progress'],expected['progress'])
            self.assertEqual(resumed['scheduler'],expected['scheduler'])
            for key in expected['model']:
                torch.testing.assert_close(resumed['model'][key],expected['model'][key],rtol=0,atol=0)
            c['output']=str(Path(d)/'smoke')
            config.write_text(json.dumps(c))
            self.launch('train_potential_distributed.py','--config',str(config),'--mock','--smoke')
            report=json.loads((Path(c['output'])/'distributed-smoke.json').read_text())
            self.assertTrue(report['acceptance_passed'])
            self.assertTrue(report['replicas_equal'])
            self.assertGreater(report['gradient_group_norms']['logits'],0)
            self.assertFalse((Path(c['output'])/'last').exists())


if __name__=='__main__':
    unittest.main()
