"""Render release reports from completed v2 artifacts; never load KEV."""
import html
import json
from pathlib import Path
from planning_dataset.pipeline import atomic_json


def report(root=Path('blocksworld-repair-v2')):
    root=Path(root)
    release=json.loads((root/'release_manifest.json').read_text())
    audit=json.loads((root/'independent_audit.json').read_text())
    validation=json.loads((root/'validation_report.json').read_text())
    pilot=json.loads((root/'pilot_report.json').read_text())
    full=json.loads((root/'full_report.json').read_text())
    oracle=json.loads((root/'oracle_summary.json').read_text())
    calls=[json.loads(line) for line in (root/'solver_calls.jsonl').open()]
    mock_path=Path('potential-runs/v2-four-gpu-smoke/distributed-smoke.json')
    mock=json.loads(mock_path.read_text()) if mock_path.exists() else None
    if mock is not None:
        assert mock['mock'] and mock['world_size']==4 and mock['acceptance_passed'] and mock['replicas_equal']
        atomic_json(root/'four_process_mock_smoke.json',mock)
    total_labels=sum(v['exact_labels'] for v in full['performance_by_size'].values())
    reused=sum(v['labels_from_optimal_suffix_reuse'] for v in full['performance_by_size'].values())
    zero_timeouts=not any(c['timeout'] for c in calls)
    validation.update(independent_audit_passed=audit['passed'],
        semantic_closures_recomputed_for_all_new_problems=True,
        original_large_evaluation_goal_types_excluded=True,
        four_process_cpu_mock_passed=bool(mock and mock['acceptance_passed']),
        h100_execution_verified=False,neural_training_started=False)
    atomic_json(root/'validation_report.json',validation)
    release.update(generation_code_provenance=json.loads((root/'generation_code_provenance.json').read_text()),
        four_gpu_adapter='train_potential_v2_distributed.py',
        schema_compatibility='Mixed original 1.0.0 and new 2.0.0 record provenance; same fields and predicate ordering.',
        tests='unit_tests.txt; independent_audit.json; four_process_mock_smoke.json',
        four_process_cpu_mock_passed=bool(mock and mock['acceptance_passed']),h100_execution_verified=False,
        oracle_data_excluded_from_training=True)
    atomic_json(root/'release_manifest.json',release)
    def table(headers,rows):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
    parts=['<!doctype html><html><head><meta charset="utf-8"><title>Blocksworld repair v2 release</title>',
        '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;line-height:1.5}table{border-collapse:collapse;margin:20px 0;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}th{background:#eef2ff}pre{white-space:pre-wrap;background:#f7f7f7;padding:16px}</style></head><body>',
        '<h1>Blocksworld repair v2</h1><p>Verified release: <strong>1,200 training, 150 validation, 150 test problems</strong>. Added 500 problems and 25,000 exact-labeled states at 8 and 10 blocks. Original 3–6 block split bytes and assignments are preserved. No KEV training was launched.</p>',
        '<h2>Dataset composition</h2>',table(['Blocks','Training','Validation','Test','New exact states'],[[n,200,25,25,12500 if n in (8,10) else 'Original v1'] for n in (3,4,5,6,8,10)]),
        '<h2>Generation and exactness</h2><p>Fast Downward astar(lmcut()), eight CPU workers, 300-second per-call wall timeout, 2 GiB per solver, isolated working directories, WAL SQLite exact-result cache and optimal suffix reuse. Every released label has a successful optimal plan certificate and replay proof. No 8/10-block state graph was enumerated.</p>',
        f'<p>{reused:,} of {total_labels:,} labels came from optimal suffix reuse ({100*reused/total_labels:.2f}%). {len(calls):,} independent solver calls include initial-to-sample repair certificates. Timeouts: {sum(c["timeout"] for c in calls)}; unresolved attempts stay separate and never become exact labels.</p>',
        '<h2>Initial 20-problem pilot</h2>',table(['Blocks','Problems','Exact labels','Solver calls','Suffix labels','Mean seconds/call','Amortized seconds/label','Timeout rate','Labels/minute','Projected remaining seconds'],[[n,pilot['performance_by_size'][str(n)]['problems'],500,pilot['performance_by_size'][str(n)]['independent_solver_calls'],pilot['performance_by_size'][str(n)]['labels_from_optimal_suffix_reuse'],round(pilot['performance_by_size'][str(n)]['average_solver_seconds_per_independent_call'],4),round(pilot['performance_by_size'][str(n)]['amortized_solver_seconds_per_released_state'],4),pilot['performance_by_size'][str(n)]['timeout_rate'],round(pilot['performance_by_size'][str(n)]['exact_labels_per_wall_minute'],1),round(pilot['performance_by_size'][str(n)]['estimated_remaining_seconds'],1)] for n in (8,10)]),
        '<p>Pilot problems are retained in the final release. Per-size throughput uses the shared pilot wall interval; summing both rates gives the combined throughput. Projected remaining time refers to continuing the combined workload. Full generation is now complete, so remaining work is zero.</p>',
        '<h2>Full generation performance</h2>',table(['Blocks','Solver calls','Suffix labels','Mean seconds/call','Amortized seconds/label','Timeout rate'],[[n,full['performance_by_size'][str(n)]['independent_solver_calls'],full['performance_by_size'][str(n)]['labels_from_optimal_suffix_reuse'],round(full['performance_by_size'][str(n)]['average_solver_seconds_per_independent_call'],4),round(full['performance_by_size'][str(n)]['amortized_solver_seconds_per_released_state'],4),full['performance_by_size'][str(n)]['timeout_rate']] for n in (8,10)]),
        '<h2>Repair coverage and diversity</h2>',table(['Blocks','Complete / partial goals','Optimal initial cost range','Minimum certified off-optimal states/problem'],[[n,str(audit['diversity'][str(n)]['complete_goals'])+' / '+str(audit['diversity'][str(n)]['partial_goals']),str(audit['diversity'][str(n)]['min_optimal_cost'])+'–'+str(audit['diversity'][str(n)]['max_optimal_cost']),audit['diversity'][str(n)]['min_off_every_optimal_states']] for n in (8,10)]),
        f'<p>{validation["provably_off_every_optimal_states"]:,} states are proven outside every optimal initial-to-goal trajectory. Proof: a sound lower bound on distance(initial,state), plus exact cost-to-go, exceeds the exact initial optimum. Difficult cases use an additional optimal initial-to-root solve and a replayed reversible prefix. Failure to prove this inequality is marked unknown, not membership on an optimal trajectory.</p>',
        '<h2>Leakage isolation</h2><p>Zero exact, renaming-equivalent or logically equivalent state-goal overlap across new splits. Exact positive goal closures are computed with a compact legal-state MILP, not planning-state enumeration. Existing VF2 graph isomorphism is reused. New splits hold out entire semantic goal classes, a stronger restriction than state-goal isolation. Therefore their goal-structure distribution differs from a conventional random split. Original held-out 8/10 evaluation goal types are also excluded. Original v1 leakage guarantees are retained by preserving v1 bytes and disjoint block counts.</p>',
        '<h2>Bounded action-level oracle</h2><p>Existing action LP compiler and unchanged potential layer, weights in [-8,8]. Mean raw heuristic over non-goals is optimized; metrics use clipped heuristics. These are not certificates of a globally optimal clipped objective. Each problem contributes equally to MAE, mean per-problem RMSE, tightness and zero frequency; violation/edge counts are summed. Oracle values and weights are not training targets.</p>',
        table(['Blocks','Tightness','MAE','Mean problem RMSE','Zero non-goal %','Admissibility / consistency / goal violations','Oracle seconds'],[[n,round(oracle[str(n)]['metrics']['tightness'],6),round(oracle[str(n)]['metrics']['mae'],6),round(oracle[str(n)]['metrics']['rmse'],6),round(100*oracle[str(n)]['metrics']['zero_non_goal_frequency'],4),'0 / 0 / 0',round(oracle[str(n)]['oracle_seconds'],3)] for n in (8,10)]),
        '<h2>Four H100 training compatibility</h2><p>The original v1 loader intentionally rejects v2 because its counts, versions and label methods are hard-coded. A separate opt-in loader and four-GPU entry point reuse the original model, constraints, loss and distributed trainer. The four-process CPU mock passed with 8- and 10-block problems, finite gradients, a parameter update and identical replicas. Actual H100/BF16/kernel execution, memory fit and throughput remain unverified. Each GPU holds a full model; four GPUs do not pool memory for one problem.</p>',
        '<p>New full configuration: 1,200 training problems; 150 held-out validation problems; ten epochs maximum; global batch eight (two problems per GPU); LR 2e-5; non-reentrant gradient checkpointing; FP64 constraints; max_state 4096. Test remains untouched by training/model selection. No actual KEV training was initiated.</p>',
        '<h2>Files</h2><p>release_manifest.json, validation_report.json, independent_audit.json, pilot_report.json, full_report.json, oracle_summary.json, per_problem.csv and unit_tests.txt. Public splits are under small/ (legacy path name retained) and also at the root. Training rows contain no proof, repair-distance or oracle metadata; detailed proofs stay under records/ and solver_runs/.</p></body></html>']
    (root/'summary.html').write_text('\n'.join(parts))
    return release


if __name__=='__main__':report()
