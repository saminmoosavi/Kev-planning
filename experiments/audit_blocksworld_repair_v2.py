"""Independent read-only audit of v2 data and separate future training adapter."""
from collections import Counter
import json
from pathlib import Path
import warnings
from planning_dataset import blocks
from planning_dataset.model import trajectory
from planning_dataset.potential_v2_data import validate_record,load_split
from experiments.blocksworld_repair_v2 import goal_closure,validate_records
from experiments.dataset_distribution import BlockRenamingRegistry,file_hash
from planning_dataset.pipeline import atomic_json


def audit(out=Path('blocksworld-repair-v2'),source=Path('blocksworld-repair-v1')):
    out=Path(out);source=Path(source)
    manifest=json.loads((out/'manifest.json').read_text())
    for p,h in manifest['protected_source_hashes'].items():
        assert file_hash(Path(p))==h,p
    release=json.loads((out/'release_manifest.json').read_text())
    assert release['counts']=={'train':1200,'validation':150,'test':150}
    result={'passed':True,'counts_by_split_and_size':{},'original_split_bytes_preserved':{},'diversity':{}}
    records=[json.loads(p.read_text()) for p in sorted((out/'records').glob('*.json'))]
    validate_records(records,out,250)
    registry=BlockRenamingRegistry();reserved=set();owners={};ids=set()
    for line in (source/'large_evaluation/evaluation.jsonl').open():
        r=json.loads(line)
        if len(r['objects']) in (8,10):reserved.add(registry.identify(r['objects'],[],r['goal_predicates']))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The hashes produced for directed graphs changed.*')
        for r in records:
            witness=trajectory(frozenset(r['initial_state']),r['initial_plan'],blocks.actions(r['objects']))[-1]
            closure=goal_closure(r['objects'],r['goal_predicates'],witness)
            assert closure==r['goal_closure']
            key=registry.identify(r['objects'],[],closure)
            assert key not in reserved,'Overlaps original held-out large evaluation goal type'
            assert key not in owners or owners[key]==r['split']
            owners[key]=r['split']
            assert r['problem_id'] not in ids;ids.add(r['problem_id'])
            for source_name in ('random','perturbed_optimal'):
                assert sum(source_name in s['sources'] for s in r['sampled_states'])>=8
    for split in ('train','validation','test'):
        original=(source/'small'/(split+'.jsonl')).read_bytes()
        data=(out/'small'/(split+'.jsonl')).read_bytes()
        assert data.startswith(original)
        assert file_hash(out/'small'/(split+'.jsonl'))==release['public_data_sha256']['small/'+split+'.jsonl']
        public=[json.loads(line) for line in data.splitlines()]
        counts=Counter(len(r['objects']) for r in public)
        expected={n:(200 if split=='train' else 25) for n in (3,4,5,6,8,10)}
        assert counts==expected,(split,counts)
        for r in public:validate_record(r,split)
        result['counts_by_split_and_size'][split]=dict(sorted(counts.items()))
        result['original_split_bytes_preserved'][split]=True
    for n in (8,10):
        rr=[r for r in records if len(r['objects'])==n]
        result['diversity'][str(n)]=dict(problems=len(rr),states=sum(len(r['sampled_states']) for r in rr),
            complete_goals=sum(r['complete_goal'] for r in rr),partial_goals=sum(not r['complete_goal'] for r in rr),
            min_optimal_cost=min(r['optimal_cost'] for r in rr),max_optimal_cost=max(r['optimal_cost'] for r in rr),
            initial_tower_counts=dict(sorted(Counter(r['structure']['initial_towers'] for r in rr).items())),
            min_off_every_optimal_states=min(sum(s['repair_metadata']['provably_off_every_optimal_trajectory'] for s in r['sampled_states']) for r in rr),
            suffix_labels=sum(s['label_origin']=='optimal_suffix' for r in rr for s in r['sampled_states']))
    assert len(load_split(out,'train'))==1200 and len(load_split(out,'validation'))==150
    result.update(new_problem_ids_unique=True,semantic_closures_independently_recomputed=True,
        cross_split_exact_state_goal_leakage=0,cross_split_renaming_equivalent_state_goal_leakage=0,
        cross_split_logically_equivalent_state_goal_leakage=0,
        original_large_evaluation_goal_types_excluded=True,full_state_space_enumerated=False,
        old_loader_unchanged=True,four_gpu_h100_fit_verified=False)
    atomic_json(out/'independent_audit.json',result)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':audit()
