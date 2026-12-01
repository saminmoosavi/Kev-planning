"""Export completed Sokoban oracle metrics/resources and existing BW comparison.

Run from the repository root after the full oracle experiment. Source artifacts
are read-only; exports are written only to sokoban-oracle-results/.
"""
import csv
import hashlib
import json
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from planning_dataset.sokoban_oracle import summarize,resources

root=Path('sokoban-oracle-results')
s=json.loads((root/'summary.json').read_text())
if not s['complete']:raise ValueError('Experiment incomplete')
problem_rows=[json.loads(line) for line in (root/'results.jsonl').read_text().splitlines()]
global_groups={d:summarize([r for r in problem_rows if r['difficulty']==d]) for d in ['easy_1_5','medium_6_12','hard_13_plus']}
(root/'difficulty_summary.json').write_text(json.dumps(global_groups,indent=2)+'\n')
(root/'grid_resources.json').write_text(json.dumps({str(n):resources([r for r in problem_rows if r['n']==n]) for n in [5,6]},indent=2)+'\n')
rows=[]
for config,methods in s['by_configuration'].items():
    for method,m in methods.items():rows.append(dict(configuration=config,difficulty='all',method=method,**m))
for config,groups in s['by_configuration_and_difficulty'].items():
    for group,methods in groups.items():
        for method,m in methods.items():rows.append(dict(configuration=config,difficulty=group,method=method,**m))
for grid,methods in s['by_grid'].items():
    for method,m in methods.items():rows.append(dict(configuration=grid+'x'+grid+'-all-box-counts',difficulty='all',method=method,**m))
with (root/'metrics.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
resources=[]
for config,r in s['resources_by_configuration'].items():resources.append(dict(configuration=config,difficulty='all',**r))
for config,groups in s['resources_by_configuration_and_difficulty'].items():
    for group,r in groups.items():resources.append(dict(configuration=config,difficulty=group,**r))
fields=list(dict.fromkeys(k for row in resources for k in row))
with (root/'resources.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(resources)
block_exact=json.loads(Path('oracle-results/summary.json').read_text())
block_conservative=json.loads(Path('conservative-oracle-results/summary.json').read_text())
comparison=dict(note='Unpaired domain comparison; BW sizes are block counts, Sokoban configurations are grid/box counts. Different tasks and difficulty distributions. BW memory was not recorded; wall times include different validation/diagnostic workloads.',
    blocksworld={n:dict(exact=m,conservative=block_conservative['by_size'][n]['all']['optimized']) for n,m in block_exact['by_size'].items()},
    sokoban={config:dict(exact=m['exact_oracle'],conservative=m['conservative_layer_conservative_bound'],exact_weights_through_conservative_layer=m['exact_layer_conservative_bound']) for config,m in s['by_configuration'].items()},
    runtime=dict(blocksworld_original_oracle_s=block_exact['elapsed_s'],blocksworld_conservative_experiment_with_gradient_diagnostics_s=block_conservative['elapsed_s'],sokoban_both_oracles_with_graph_validation_s=s['elapsed_s']),
    memory=dict(blocksworld=None,sokoban=s['memory']))
(root/'blocksworld_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
protected=json.loads((root/'protected_hashes.json').read_text())
changed=[]
for name,expected in protected.items():
    path=Path(name)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:changed.append(name)
if changed:raise ValueError(f'Protected artifacts changed: {changed}')
validation=dict(s['validation'],invalid_states=sum(r['validation']['invalid_states'] for r in problem_rows),label_mismatches=sum(r['validation']['label_mismatches'] for r in problem_rows),deadlock_sidecar_states_verified=sum(r['validation'].get('stored_deadlocks_verified',0) for r in problem_rows))
report=dict(problems=s['problems'],complete=s['complete'],source_unchanged=s['source_unchanged'],protected_files_verified=len(protected),protected_files_changed=changed,
    layout_overlap=s['layout_overlap'],validation=validation,
    violations={mode:{k:sum(m[mode][k] for m in s['by_configuration'].values()) for k in ['admissibility_violations','consistency_violations','goal_zero_violations']} for mode in s['by_configuration']['5x5-1box']})
(root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
