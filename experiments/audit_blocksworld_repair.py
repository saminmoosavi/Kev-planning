"""Read-only verification of corrected Blocksworld data and bounded labels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import numpy as np
from planning_dataset import blocks
from planning_dataset.model import trajectory,reverse_bfs
from planning_dataset.pipeline import atomic_json
from .dataset_distribution import BlockRenamingRegistry,digest,file_hash
from .blocksworld_repair_dataset import profile,graph,SPLITS,training_export


def audit(out):
    manifest=json.loads((out/'manifest.json').read_text());root=Path(manifest['config']['root'])
    changed=[p for p,h in manifest['protected_source_hashes'].items() if file_hash(root/p)!=h]
    assert not changed,changed
    originals={json.loads(line)['problem_id']:json.loads(line) for split in SPLITS for line in (root/'dataset-1000'/(split+'.jsonl')).open()}
    raw=BlockRenamingRegistry();closed=BlockRenamingRegistry();sets={mode:{s:set() for s in SPLITS} for mode in ('named','renamed','semantic')}
    seen=set();original_released=set();original_quarantine=set();new_count=states=0;records=[]
    old_semantic=set();new_semantic=set();class_costs=defaultdict(set)
    for split in SPLITS:
        for line in (out/'small'/(split+'.jsonl')).open():
            public=json.loads(line);pid=public['problem_id'];r=json.loads((out/'small/records'/(pid+'.json')).read_text())
            assert public==training_export(r)
            assert all('repair_metadata' not in sample and 'trace_from_initial' not in sample for sample in public['sampled_states'])
            old=originals[pid];records.append(r)
            assert pid not in seen;seen.add(pid);assert r['split']==split and r['training_eligible']==(split=='train')
            for field in ('objects','initial_state','goal_predicates','grounded_predicates','domain_pddl','problem_pddl','optimal_cost'):assert r[field]==old[field]
            g,d,start,excess,closure,_,_=profile(r);assert list(closure)==r['goal_closure_for_isolation']
            original_states={tuple(s['predicates']):s for s in old['sampled_states']};sampled=set()
            assert any(s['predicates']==r['initial_state'] for s in r['sampled_states'])
            for s in old['sampled_states']:old_semantic.add(closed.identify(r['objects'],s['predicates'],closure))
            for s in r['sampled_states']:
                state=frozenset(s['predicates']);i=g['index'][state];states+=1
                assert state not in sampled;sampled.add(state);assert blocks.valid(state,r['objects'])
                assert int(d[i])==s['optimal_cost_to_go']
                assert (s['optimal_cost_to_go']==0)==(set(r['goal_predicates'])<=state)
                m=s['repair_metadata'];assert m['shortest_initial_to_state']==int(start[i])
                assert m['minimum_detour_excess']==int(excess[i]);assert m['on_any_optimal_trajectory']==(excess[i]==0)
                if s['original_sample']:
                    source=original_states[tuple(s['predicates'])]
                    for field in ('optimal_cost_to_go','sources','label_method'):assert s[field]==source[field]
                    original_released.add((pid,tuple(s['predicates'])))
                else:
                    new_count+=1;assert excess[i]>0 and d[i]>0
                    assert tuple(s['predicates']) not in original_states
                    history=trajectory(frozenset(r['initial_state']),s['trace_from_initial'],g['actions'])
                    assert history[-1]==state and all(blocks.valid(v,r['objects']) for v in history)
                    assert len(history)-1==s['trace_length']
                    assert s['observed_history_excess']==s['trace_length']+int(d[i])-r['optimal_cost']
                named=digest([r['objects'],r['goal_predicates'],s['predicates']]);rc=raw.identify(r['objects'],state,r['goal_predicates']);cc=closed.identify(r['objects'],state,closure)
                sets['named'][split].add(named);sets['renamed'][split].add(rc);sets['semantic'][split].add(cc);new_semantic.add(cc);class_costs[cc].add(s['optimal_cost_to_go'])
    assert all(len(values)==1 for values in class_costs.values())
    for n in (3,4,5,6):
        for split,target in [('train',200),('validation',25),('test',25)]:
            assert sum(len(r['objects'])==n and r['split']==split for r in records)==target
    for split,explicit,effective in [('train',398,542),('validation',50,68),('test',49,68)]:
        group=[r for r in records if r['split']==split]
        assert sum(r['complete_goal_as_stored'] for r in group)==explicit
        assert sum(r['effective_complete_goal'] for r in group)==effective
    assert seen==set(originals) and old_semantic<=new_semantic
    for mode,by_split in sets.items():
        assert not(by_split['train']&by_split['validation'] or by_split['train']&by_split['test'] or by_split['validation']&by_split['test']),mode
    for line in (out/'audit_only/isolation_removed_states.jsonl').open():
        q=json.loads(line);s=q['sample']
        if s['original_sample']:original_quarantine.add((q['problem_id'],tuple(s['predicates'])))
    all_original={(pid,tuple(s['predicates'])) for pid,r in originals.items() for s in r['sampled_states']}
    assert not original_released&original_quarantine
    assert original_released|original_quarantine==all_original
    independent=0
    for n in (3,4,5,6):
        for complete in (False,True):
            group=sorted([r for r in records if len(r['objects'])==n and r['complete_goal_as_stored']==complete],key=lambda r:r['optimal_cost'])
            for r in [group[0],group[-1]]:
                distances=reverse_bfs(frozenset(r['initial_state']),frozenset(r['goal_predicates']),blocks.actions(r['objects']),10000)
                g,d,_,_,_,_,_=profile(r)
                assert all(int(d[g['index'][s]])==cost for s,cost in distances.items())
                independent+=1
    large=out/'large_evaluation';tasks=json.loads((root/'blocksworld-scalability/manifest.json').read_text())['tasks']
    candidates={p.stem:json.loads(p.read_text()) for p in (large/'candidates').glob('*.json')}
    assert len(candidates)==150
    exact=timeout=0;known_off=unknown_membership=0
    for sid,c in candidates.items():
        actions=blocks.actions(c['objects']);state=frozenset(c['state'])
        history=trajectory(frozenset(c['initial']),c['trace_from_initial'],actions)
        assert history[-1]==state
        upper=trajectory(state,c['upper_bound_plan'],actions)
        assert set(c['goal'])<=upper[-1] and len(c['upper_bound_plan'])==c['constructive_upper_bound']
        assert all(blocks.valid(s,c['objects']) for s in history+upper)
        if c['initial_optimal_cost'] is not None:
            initial_plan=json.loads((root/'blocksworld-scalability/plans'/(c['problem_id']+'.json')).read_text())
            assert state not in set(trajectory(frozenset(c['initial']),initial_plan['actions'],actions));known_off+=1
        else:assert c['on_known_optimal_trajectory'] is None;unknown_membership+=1
        attempt=json.loads((large/'attempts'/(sid+'.json')).read_text())
        if attempt['status']=='exact':
            exact+=1;result=attempt['result']
            assert result['returncode']==0 and not attempt['timeout'] and 'astar(lmcut())' in result['command']
            assert f"--overall-time-limit {manifest['config']['state_timeout']}s" in result['command']
            assert f"--overall-memory-limit {manifest['config']['memory_mib']}M" in result['command']
            plan=json.loads((large/'plans'/(sid+'.json')).read_text())
            assert len(plan['actions'])==plan['cost']==attempt['exact_cost_to_go']<=c['constructive_upper_bound']
            assert set(c['goal'])<=trajectory(state,plan['actions'],actions)[-1]
            text=Path(result['sas_plan_file']).read_text();certificate=re.search(r';\s*cost\s*=\s*(\d+)\s*\(unit cost\)',text)
            assert certificate and int(certificate[1])==plan['cost']==result['plan_cost']==result['plan_length']
        else:
            assert attempt['exact_cost_to_go'] is None
            assert attempt['solution_upper_bound']==c['constructive_upper_bound'];timeout+=attempt['timeout']
    evaluation=[json.loads(line) for line in (large/'evaluation.jsonl').open()]
    assert len(evaluation)==50 and {r['problem_id'] for r in evaluation}=={t['problem_id'] for t in tasks}
    all_ids=set();old_count=new_large_count=0
    for r in evaluation:
        assert not r['training_eligible'] and r['split']=='evaluation_only' and len(r['objects'])>=8
        states_here=set()
        for s in r['sampled_states']:
            key=tuple(s['predicates']);assert key not in states_here;states_here.add(key)
            if s['original_sample']:
                old_count+=1;source=json.loads((root/'blocksworld-scalability/records'/(r['problem_id']+'.json')).read_text())
                old_sample=next(v for v in source['sampled_states'] if v['predicates']==s['predicates'])
                for field in ('optimal_cost_to_go','sources','label_method'):assert s[field]==old_sample[field]
            else:
                new_large_count+=1;a=json.loads((large/'attempts'/(s['source_state_id']+'.json')).read_text())
                assert a['status']=='exact' and s['optimal_cost_to_go']==a['exact_cost_to_go']
    assert old_count==963 and new_large_count==exact
    assert sum(1 for _ in (large/'unresolved_states.jsonl').open())==150-exact
    result=dict(valid=True,version=manifest['config']['version'],small_problems=1000,small_states=states,new_small_exact_states=new_count,
        original_samples_accounted_for=len(all_original),original_samples_quarantined=len(original_quarantine),
        original_semantic_contexts_retained=len(old_semantic),original_semantic_contexts_lost=0,
        cross_split_exact_overlap=0,cross_split_renamed_overlap=0,cross_split_logical_goal_overlap=0,
        independent_small_graph_regressions=independent,conflicting_semantic_class_labels=0,balanced_stored_and_effective_goal_types=True,large_problems=50,large_candidate_states=150,
        exact_new_large_labels=exact,unresolved_large_states=150-exact,timeouts=timeout,
        known_initial_optimum_off_saved_path_candidates=known_off,unknown_initial_optimum_membership_candidates=unknown_membership,
        original_large_exact_labels_retained=963,protected_source_files_unchanged=len(manifest['protected_source_hashes']),
        larger_full_state_space_enumerated=False,training_started=False,search_proof_metadata_excluded_from_public_jsonl=True)
    atomic_json(out/'validation_report.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('dataset',type=Path)
    args=parser.parse_args();print(json.dumps(audit(args.dataset),indent=2))
