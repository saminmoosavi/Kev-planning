"""Repeat the extended diagnostic for a start still clipped after 100 steps.

Run from the repository root after the default conservative oracle experiment.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import torch
from planning_dataset.constraints import blocksworld_layer
from planning_dataset.conservative_oracle import auxiliary_loss
from planning_dataset.oracle import state_graph,exact_distances
from planning_dataset.constraint_benchmark import evaluate
import numpy as np
torch.set_num_threads(1)
rows=[json.loads(l) for l in Path('conservative-oracle-results/results.jsonl').read_text().splitlines()]
target=next(r for r in rows if r['optimization_diagnostic'] and r['optimization_diagnostic']['combined']['zero_non_goal_frequency']==1)
records=[json.loads(l) for split in ['train','validation','test'] for l in Path('dataset-1000',split+'.jsonl').read_text().splitlines()]
generator=torch.Generator().manual_seed(42);start=None
for r in sorted(records,key=lambda r:(len(r['objects']),r['problem_id'])):
 for std in [.1,1.,10.]:
  vector=torch.randn(len(r['grounded_predicates']),generator=generator,dtype=torch.float64)*std
  if r['problem_id']==target['problem_id'] and std==10.:start=vector;record=r
 if start is not None:break
layer=blocksworld_layer(record);pred=record['grounded_predicates']
x=torch.tensor([[float(p in s['predicates']) for p in pred] for s in record['sampled_states']],dtype=torch.float64)
y=torch.tensor([s['optimal_cost_to_go'] for s in record['sampled_states']],dtype=torch.float64)
w=start.clone().requires_grad_();optimizer=torch.optim.Adam([w],lr=.05)
history=[];first_escape=None
for step in range(1001):
 out=layer(w,x,y);aux=auxiliary_loss(out,y)
 if (out.heuristic[y>0]>1e-7).any() and first_escape is None:first_escape=step
 if step in [0,100,200,500,1000]:history.append(dict(step=step,primary_mse=out.mse.item(),auxiliary_mse=aux.item(),max_non_goal_raw=out.raw_heuristic[y>0].detach().max().item(),tightness=float((out.heuristic[y>0]/y[y>0]).detach().mean()),scale=out.scale.item()))
 if step<1000:
  optimizer.zero_grad();(out.mse+.1*aux).backward();optimizer.step()
states,index,features,edges,reverse,_=state_graph(tuple(record['objects']),tuple(pred))
goals=np.asarray([i for i,s in enumerate(states) if set(record['goal_predicates'])<=s]);exact=exact_distances(reverse,goals);sampled=np.asarray([index[frozenset(s['predicates'])] for s in record['sampled_states']])
metrics,_=evaluate(features,edges,exact,goals,sampled,out.weights.detach().numpy(),out.goal_lower_bound.item())
report=dict(problem_id=record['problem_id'],initial_std=10.,seed=42,steps=1000,aux_weight=.1,learning_rate=.05,first_escape_step=first_escape,history=history,metrics=metrics)
Path('conservative-oracle-results/extended_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
