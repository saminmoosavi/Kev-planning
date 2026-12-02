"""Opt-in v2 loader. The v1 loader and active training processes are unchanged."""
import json
import hashlib
from pathlib import Path
import torch
from . import blocks
from .potential_training import Problem,features

COUNTS={'train':1200,'validation':150,'test':150}


def validate_record(r,split):
    if split not in COUNTS or r['split']!=split or r['training_eligible']!=(split=='train'):
        raise ValueError('Wrong split or eligibility')
    n=len(r['objects'])
    if n not in (3,4,5,6,8,10):raise ValueError('Unsupported block size')
    if r['domain_pddl']!=blocks.DOMAIN:raise ValueError('Unsupported domain')
    expected=sorted(set().union(*(a.pre|a.add|a.delete for a in blocks.actions(r['objects']))))
    if r['grounded_predicates']!=expected:raise ValueError('Predicate ordering mismatch')
    if r['dataset_version']!=('1.0.0' if n<=6 else '2.0.0'):raise ValueError('Wrong record provenance version')
    states=[frozenset(s['predicates']) for s in r['sampled_states']]
    y=torch.tensor([s['optimal_cost_to_go'] for s in r['sampled_states']],dtype=torch.float64)
    methods={'reverse-bfs'} if n<=6 else {'fast-downward-astar-lmcut','optimal-plan-suffix'}
    if not states or len(set(states))!=len(states) or (n>6 and len(states)!=50):raise ValueError('Invalid state count')
    if not torch.isfinite(y).all() or (y<0).any() or (y!=y.round()).any():raise ValueError('Invalid exact costs')
    if any(s['label_method'] not in methods for s in r['sampled_states']):raise ValueError('Inexact label provenance')
    if any(not blocks.valid(s,r['objects']) for s in states):raise ValueError('Invalid state')
    if any((v==0)!=(set(r['goal_predicates'])<=s) for s,v in zip(states,y.tolist())):raise ValueError('Goal label mismatch')
    if frozenset(r['initial_state']) not in states:raise ValueError('Missing initial state')
    index=states.index(frozenset(r['initial_state']))
    if y[index]!=r['optimal_cost']:raise ValueError('Initial cost mismatch')
    features(states,expected)
    return Problem(r,tuple(expected),states,y)


def load_split(root,split):
    if split not in ('train','validation'):raise ValueError('Test set is not available during model selection')
    root=Path(root);release=json.loads((root/'release_manifest.json').read_text())
    if release['version']!='2.0.0' or release['release_status']!='verified':raise ValueError('Unverified v2 release')
    path=root/'small'/(split+'.jsonl')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=release['public_data_sha256']['small/'+path.name]:raise ValueError('Dataset checksum mismatch')
    result=[validate_record(json.loads(line),split) for line in path.open()]
    if len(result)!=COUNTS[split] or len({p.record['problem_id'] for p in result})!=len(result):raise ValueError('Wrong count/duplicate IDs')
    return result
