"""Independent checks of released distribution tables and preserved source data."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from PIL import Image
import numpy as np
from .dataset_distribution import COHORTS,SPLITS,SOURCES,file_hash,write_json
from .dataset_distribution_report import load_csv_rows


def audit(out):
    manifest=json.loads((out/'input_manifest.json').read_text());root=Path(manifest['root'])
    assert all(file_hash(root/p)==h for p,h in manifest['protected_hashes'].items())
    problems=load_csv_rows(out/'problems.csv');states=load_csv_rows(out/'states.csv')
    assert len(problems)==2035 and len(states)==90013
    assert len({r['problem_id'] for r in problems})==2035
    pmap={r['problem_id']:r for r in problems};smap={(r['problem_id'],r['sample_index']):r for r in states}
    assert len(smap)==len(states)
    scanned=0
    for cohort,directory in COHORTS.items():
        for split in SPLITS:
            with (root/directory/(split+'.jsonl')).open() as stream:
                for line in stream:
                    record=json.loads(line);pid=record['problem_id'];p=pmap[pid]
                    assert p['cohort']==cohort and p['split']==split
                    assert p['grounded_predicates']==len(record['grounded_predicates'])
                    assert p['sampled_states']==len(record['sampled_states'])
                    assert p['optimal_plan_length']==record['optimal_cost']
                    named=[]
                    for i,sample in enumerate(record['sampled_states']):
                        row=smap[(pid,i)];scanned+=1
                        assert row['cost_to_go']==sample['optimal_cost_to_go']
                        assert row['sources']=='+'.join(sorted(sample['sources']))
                        assert row['source_count']==len(sample['sources'])
                        assert abs(row['normalized_cost_to_go']-sample['optimal_cost_to_go']/record['optimal_cost'])<1e-12
                        assert row['is_goal']==(set(record['goal_predicates'])<=set(sample['predicates']))
                        assert row['is_goal']==(row['cost_to_go']==0)
                        named.append(row['state_named_key'])
                    assert len(named)==len(set(named))
    statistics=json.loads((out/'statistics.json').read_text());tables=statistics['tables']
    assert not statistics['quality_issues'] and not statistics['label_conflicts']
    costs=defaultdict(set)
    for r in states:costs[(r['cohort'],r['state_goal_equivalent_key'])].add(r['cost_to_go'])
    assert all(len(v)==1 for v in costs.values())
    comparisons=0
    for cohort in COHORTS:
        pp=[r for r in problems if r['cohort']==cohort];ss=[r for r in states if r['cohort']==cohort]
        c=next(r for r in tables['composition'] if r['cohort']==cohort and r['size']=='all' and r['split']=='all')
        assert c['problems']==len(pp) and c['sampled_states']==len(ss)
        assert c['unique_named_problems']==len({r['problem_named_key'] for r in pp})==len(pp)
        assert c['unique_equivalent_problems']==len({r['problem_equivalent_key'] for r in pp})
        for metric,values in [('optimal_plan_length',[r['optimal_plan_length'] for r in pp]),
                              ('cost_to_go',[r['cost_to_go'] for r in ss]),('normalized_cost_to_go',[r['normalized_cost_to_go'] for r in ss])]:
            r=next(v for v in tables['difficulty'] if v['cohort']==cohort and v['size']=='all' and v['split']=='all' and v['metric']==metric)
            for field,value in [('mean',np.mean(values)),('median',np.median(values)),('std_population',np.std(values)),
                                ('q1',np.quantile(values,.25)),('q3',np.quantile(values,.75)),('max',max(values))]:
                assert abs(r[field]-value)<1e-10,(cohort,metric,field)
        credits=[r for r in tables['source_composition'] if r['cohort']==cohort and r['size']=='all' and r['split']=='all']
        assert abs(sum(r['fractional_credit_fraction'] for r in credits)-1)<1e-10
        for r in credits:assert r['membership_count']==sum(r['source'] in s['sources'].split('+') for s in ss)
        for rows,entity,fields in [(pp,'problem',('problem_named_key','problem_equivalent_key')),
                                   (ss,'state',('state_named_key','state_equivalent_key')),
                                   (ss,'state_goal',('state_goal_named_key','state_goal_equivalent_key'))]:
            for mode,field in zip(('named','equivalent'),fields):
                for left,right in [('train','validation'),('train','test'),('validation','test')]:
                    a=[r for r in rows if r['split']==left];b=[r for r in rows if r['split']==right]
                    ak={r[field] for r in a};bk={r[field] for r in b};shared=ak&bk
                    r=next(v for v in tables['cross_split_overlap'] if v['cohort']==cohort and v['size']=='all' and v['entity']==entity and v['equivalence']==mode and v['left_split']==left and v['right_split']==right)
                    assert r['shared_classes']==len(shared)
                    assert r['left_records_affected']==sum(v[field] in shared for v in a)
                    assert r['right_records_affected']==sum(v[field] in shared for v in b)
                    comparisons+=1
    large=[r for r in states if r['cohort']=='blocksworld_large_exact']
    assert len(large)==963 and all(r['sources']=='optimal' and r['on_saved_optimal_trajectory'] for r in large)
    attempts=tables['large_attempts'];assert len(attempts)==50 and sum(r['solved'] for r in attempts)==35
    for row in attempts:
        if not row['solved']:assert row['optimal_cost'] is None
    for key in {(r['cohort'],r['size']) for r in tables['suggested_cost_weights']}:
        rr=[r for r in tables['suggested_cost_weights'] if (r['cohort'],r['size'])==key]
        assert all(r['applied'] is False for r in rr)
        assert abs(sum(r['proposed_tempered_cost_weight']*r['training_states'] for r in rr)/sum(r['training_states'] for r in rr)-1)<1e-10
    figures=json.loads((out/'figure_index.json').read_text());assert len(figures)==10
    for fig in figures:
        for suffix in ('pdf','svg','png'):assert (out/'figures'/(fig['name']+'.'+suffix)).stat().st_size>1000
        with Image.open(out/fig['path']) as image:assert image.width>=2000 and image.height>=900;image.verify()
    assert (out/'distribution_report.pdf').read_bytes().startswith(b'%PDF')
    html=(out/'report.html').read_text();assert html.count('data:image/png;base64,')==10
    result=dict(valid=True,problems=len(problems),exact_labels_scanned=scanned,unique_problem_ids=2035,
        inconsistent_equivalent_state_goal_cost_classes=0,within_problem_duplicate_states=0,
        independently_recomputed_cross_split_tables=comparisons,publication_figures=10,figure_formats=['PDF','SVG','300dpi PNG'],
        protected_source_files_unchanged=len(manifest['protected_hashes']),no_training_performed=True)
    write_json(out/'validation_report.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    args=parser.parse_args();print(json.dumps(audit(args.report),indent=2))
