"""Audit larger action-level oracle artifacts without enumerating any state graph."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from planning_dataset import blocks
from planning_dataset.constraints import blocksworld_layer
from planning_dataset.model import trajectory
from planning_dataset.pipeline import atomic_json


def audit(out):
    torch.set_num_threads(1)
    manifest = json.loads((out/'manifest.json').read_text())
    for name, expected in manifest['protected_hashes'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    source = Path(manifest['config']['dataset'])
    legacy = json.loads((source/'protected_hashes.json').read_text())
    for name, expected in legacy.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    summary = json.loads((out/'summary.json').read_text())
    assert summary['complete'] and summary['problems']==35 and summary['sampled_states']==963
    tol = manifest['config']['tolerance']
    state_count = action_count = edge_count = goal_count = 0
    recomputed = {}
    for pid in manifest['problem_ids']:
        row = json.loads((out/'records'/(pid+'.json')).read_text())
        record = json.loads((source/'records'/(pid+'.json')).read_text())
        optimal = json.loads((source/'plans'/(pid+'.json')).read_text())
        attempt = json.loads((source/'attempts'/(pid+'.json')).read_text())
        assert attempt['status']=='solved' and attempt['returncode']==0 and 'astar(lmcut())' in attempt['command']
        states = trajectory(frozenset(record['initial_state']),optimal['actions'],blocks.actions(record['objects']))
        exact = {s:len(states)-1-i for i,s in enumerate(states)}
        layer = blocksworld_layer(record)
        w = torch.tensor([row['weights'][p] for p in record['grounded_predicates']],dtype=torch.float64)
        sample = torch.tensor([[float(p in s['predicates']) for p in record['grounded_predicates']]
                               for s in record['sampled_states']],dtype=torch.float64)
        output = layer(w,sample)
        assert abs(output.scale.item()-1) <= tol
        assert row['lp']['solver_status']==0
        assert abs(output.raw_heuristic.mean().item()-row['lp']['solver_objective'])<=tol
        assert torch.equal(layer.action_effect_matrix,layer.fixed_effect_matrix)
        assert not layer.uncertain_add_matrix.any() and not layer.uncertain_delete_matrix.any()
        assert (layer.transition_upper_bounds(output.weights)-layer.action_costs).max()<=tol
        actions = blocks.actions(record['objects'])
        assert len(actions)==row['actions']==2*len(record['objects'])**2
        action_count += len(actions)
        goal = torch.tensor([[float(p in record['goal_predicates']) for p in record['grounded_predicates']]],dtype=torch.float64)
        assert blocks.valid(frozenset(record['goal_predicates']),record['objects'])
        assert not layer.goal_unknown.any()
        assert layer(w,goal).heuristic.item()<=tol
        goal_count += 1
        labels, predictions = [], []
        index = {p:i for i,p in enumerate(record['grounded_predicates'])}
        for i, (saved, original) in enumerate(zip(row['samples'],record['sampled_states'])):
            state = frozenset(original['predicates'])
            assert original['label_method']=='optimal-plan-suffix'
            assert saved['exact_cost_to_go']==original['optimal_cost_to_go']==exact[state]
            assert saved['predicates']==original['predicates']
            h = output.heuristic[i].item()
            assert abs(saved['heuristic']-h)<=tol
            assert abs(saved['raw_heuristic']-output.raw_heuristic[i].item())<=tol
            assert h<=saved['exact_cost_to_go']+tol
            labels.append(saved['exact_cost_to_go']);predictions.append(h)
            for action in actions:
                if action.pre<=state:
                    target=action.apply(state)
                    target_potential=sum(output.weights[index[p]].item() for p in target)
                    ht=max(0,output.goal_lower_bound.item()-target_potential)
                    assert h-ht<=1+tol
                    edge_count+=1
        assert len(row['samples'])==len(record['sampled_states'])
        state_count+=len(labels)
        recomputed.setdefault(str(row['blocks']),[]).append((np.asarray(labels),np.asarray(predictions)))
        w.requires_grad_();actual=layer(w,sample,torch.tensor(labels,dtype=torch.float64));actual.mse.backward()
        assert torch.isfinite(w.grad).all()
    for n, data in recomputed.items():
        y=np.concatenate([d[0] for d in data]);h=np.concatenate([d[1] for d in data]);ng=y>0
        r=summary['by_blocks'][n]
        assert abs(r['tightness']-np.mean(h[ng]/y[ng]))<=tol
        assert abs(r['mae']-np.mean(abs(h-y)))<=tol
        assert abs(r['rmse']-np.sqrt(np.mean((h-y)**2)))<=tol
        assert r['admissibility_violations']==r['action_consistency_violations']==r['goal_zero_violations']==0
        assert r['zero_non_goal_frequency']==np.mean(h[ng]<=tol)
    regression=json.loads((out/'regression'/'summary.json').read_text())
    assert regression['passed'] and regression['problems']==16
    assert regression['max_conservative_objective_difference']<=tol
    report=dict(valid=True,problems=len(manifest['problem_ids']),exact_labels=state_count,
                grounded_action_constraints_verified=action_count,sampled_transitions_verified=edge_count,
                goal_zero_guaranteed_problems=goal_count,finite_gradient_checks=len(manifest['problem_ids']),
                larger_complete_state_space_enumerated=False,small_regression_problems=16,
                protected_files_unchanged=len(manifest['protected_hashes']),legacy_protected_files_unchanged=len(legacy))
    atomic_json(out/'validation_report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.results),indent=2))
