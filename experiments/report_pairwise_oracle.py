"""Audit and export the separate ten-problem pairwise oracle experiment."""
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from planning_dataset.pairwise_oracle import full_graph,feature_matrix,MODES

root=Path('pairwise-oracle-pilot-final')
summary=json.loads((root/'summary.json').read_text())
if not summary['complete']:raise ValueError('Pairwise experiment incomplete')
rows=[json.loads(l) for l in (root/'results.jsonl').read_text().splitlines()]
exports=[];max_baseline_difference=0.;legal_states=legal_edges=deadlocks=0
for row in rows:
    record=json.loads((Path('sokoban-1000/records')/(row['problem_id']+'.json')).read_text())
    graph=full_graph(record);legal_states+=len(graph['dist']);legal_edges+=len(graph['source']);deadlocks+=int(np.sum(graph['dist']<0))
    for mode in MODES:
        result=row['models'][mode]
        if not result['full_lp_optimality_certified'] or result['solver_status']!=0:raise ValueError('Unverified optimum')
        X=feature_matrix(graph['robot'],graph['boxes'],result['feature_spec'])
        potential=np.asarray(X@np.asarray(result['weights'])).ravel()
        raw=result['goal_potential_lower_bound']-potential;h=np.maximum(raw,0);finite=graph['dist']>=0
        assert np.max(potential[graph['target']]-potential[graph['source']]-1)<=1e-7
        assert np.max(h[graph['source']]-h[graph['target']]-1)<=1e-7
        assert np.max(h[finite]-graph['dist'][finite])<=1e-7
        assert np.max(h[graph['goal_ids']])<=1e-7
        assert np.allclose(h[graph['sampled']],result['sample_predictions'],atol=1e-7)
        assert abs(raw[graph['sampled']].mean()-result['objective'])<=1e-7
        assert result['feature_spec']['total_weights']==len(result['weights'])
        for name,value in result['checks'].items():
            if name.endswith('_violations'):assert value==0
        exports.append(dict(problem_id=row['problem_id'],grid=row['n'],boxes=row['boxes'],optimal_initial_cost=row['optimal_cost'],mode=mode,
            weights=result['feature_spec']['total_weights'],single_weights=result['feature_spec']['linear_weights'],
            robot_box_weights=result['feature_spec']['robot_box_weights'],box_box_weights=result['feature_spec']['box_box_weights'],
            auxiliary_variables=result.get('lp_auxiliary_variables'),lp_seconds=result['lp_seconds'],model_seconds=result['elapsed_s'],
            peak_worker_rss_mib=result['observed_peak_rss_mib'],rss_increase_mib=result['observed_rss_increase_mib'],
            tightness=result['metrics']['tightness'],mae=result['metrics']['mae'],rmse=result['metrics']['rmse'],zero_non_goal_frequency=result['metrics']['zero_non_goal_frequency'],
            objective=result['objective'],**{key:value for key,value in result['checks'].items() if key.endswith('_violations')}))
    max_baseline_difference=max(max_baseline_difference,abs(row['models']['linear']['objective']-row['existing_linear_objective']))
with (root/'per_problem.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(exports[0]));writer.writeheader();writer.writerows(exports)
# Model/configuration aggregate CSV, including the original unchanged linear metrics.
aggregates=[]
for config,methods in [('all',summary['all']),*summary['by_configuration'].items()]:
    for mode,stats in methods.items():aggregates.append(dict(configuration=config,mode=mode,**{k:v for k,v in stats.items() if k!='violations'},**stats.get('violations',{})))
fields=list(dict.fromkeys(k for row in aggregates for k in row))
with (root/'comparison.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(aggregates)
protected=json.loads((root/'protected_hashes.json').read_text());changed=[]
for name,expected in protected.items():
    h=hashlib.sha256()
    with Path(name).open('rb') as stream:
        for data in iter(lambda:stream.read(1048576),b''):h.update(data)
    if h.hexdigest()!=expected:changed.append(name)
if changed:raise ValueError(f'Protected files changed: {changed}')
report=dict(problems=len(rows),optimal_models=len(rows)*len(MODES),finite_labels=sum(r['models']['linear']['metrics']['states'] for r in rows),
    legal_states=legal_states,legal_transitions=legal_edges,deadlock_states=deadlocks,
    maximum_linear_objective_difference_from_existing=max_baseline_difference,
    all_saved_weights_verified=True,all_constraint_violations=0,protected_files_verified=len(protected),changed_protected_files=changed,
    scope='Same ten representative Sokoban instances; all legal fixed-box-count states/transitions, including deadlocks and initially unreachable states; metrics on original finite samples only.')
(root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
