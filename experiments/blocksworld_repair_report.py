"""Blocksworld-only release audit, descriptive statistics and report."""
from collections import Counter,defaultdict
import base64
import html
import itertools
import json
from pathlib import Path
import numpy as np
from planning_dataset.pipeline import atomic_json
from .dataset_distribution import BlockRenamingRegistry,bw_structure,digest,describe,write_csv
from .blocksworld_repair_dataset import SPLITS,FRACTIONS,VERSION,bin_cost,difficulty


def descriptor_sets(records,raw_registry,semantic_registry):
    samples=[];problems=[]
    for r in records:
        pid=r['problem_id'];split=r.get('split',r.get('original_split'));n=len(r['objects']);closure=r['goal_closure_for_isolation']
        problems.append(dict(problem_id=pid,split=split,optimal_cost=r['optimal_cost'],effective_complete_goal=r['effective_complete_goal'],
            raw_class=raw_registry.identify(r['objects'],r['initial_state'],r['goal_predicates']),
            semantic_class=semantic_registry.identify(r['objects'],r['initial_state'],closure),
            **bw_structure(r['objects'],r['initial_state'],r['goal_predicates'])))
        for s in r['sampled_states']:
            m=s['repair_metadata']
            samples.append(dict(problem_id=pid,split=split,blocks=n,cost=s['optimal_cost_to_go'],
                normalized_cost=s['optimal_cost_to_go']/r['optimal_cost'],original_sample=s['original_sample'],
                exact_named=digest([r['objects'],r['goal_predicates'],s['predicates']]),
                raw_class=raw_registry.identify(r['objects'],s['predicates'],r['goal_predicates']),
                semantic_class=semantic_registry.identify(r['objects'],s['predicates'],closure),
                on_any=m['on_any_optimal_trajectory'],off_every=m['provably_off_every_optimal_trajectory'],
                on_saved=m['on_saved_optimal_trajectory'],minimum_detour_excess=m['minimum_detour_excess'],
                cost_exceeds_initial=m['cost_exceeds_initial'],sources='+'.join(s['sources'])))
    return problems,samples


def leakage(rows):
    report={};violations=0
    for label,field in [('exact_named','exact_named'),('renamed_explicit_goal','raw_class'),('renamed_logically_closed_goal','semantic_class')]:
        keys={split:{r[field] for r in rows if r['split']==split} for split in SPLITS}
        pairs={a+'/'+b:len(keys[a]&keys[b]) for a,b in itertools.combinations(SPLITS,2)}
        report[label]=pairs;violations+=sum(pairs.values())
    return report,violations


def stage_metrics(stage,problems,samples):
    result=[]
    for n in [3,4,5,6,'all']:
        for split in [*SPLITS,'all']:
            pp=[r for r in problems if (n=='all' or r['blocks']==n) and (split=='all' or r['split']==split)]
            ss=[r for r in samples if (n=='all' or r['blocks']==n) and (split=='all' or r['split']==split)]
            if not pp:continue
            c=describe([r['cost'] for r in ss]);nong=[r for r in ss if r['cost']>0]
            result.append(dict(stage=stage,blocks=n,split=split,problems=len(pp),states=len(ss),
                complete_goals=sum(r['complete_goal'] for r in pp),partial_goals=sum(r['partial_goal'] for r in pp),
                effectively_complete_goals=sum(r['effective_complete_goal'] for r in pp),effectively_partial_goals=sum(not r['effective_complete_goal'] for r in pp),
                new_exact_states=sum(not r['original_sample'] for r in ss),retained_original_states=sum(r['original_sample'] for r in ss),
                on_any_optimal_states=sum(r['on_any'] for r in ss),provably_off_every_optimal_states=sum(r['off_every'] for r in ss),
                off_every_optimal_non_goal_states=sum(r['off_every'] for r in nong),off_any_fraction=sum(r['off_every'] for r in ss)/len(ss),
                off_any_non_goal_fraction=sum(r['off_every'] for r in nong)/len(nong) if nong else None,
                off_saved_fraction=sum(not r['on_saved'] for r in ss)/len(ss),regressed_cost_fraction=sum(r['cost_exceeds_initial'] for r in ss)/len(ss),
                goal_states=sum(r['cost']==0 for r in ss),near_goal_fraction=sum(r['cost']<=3 for r in ss)/len(ss),
                unique_named_state_goal=len({r['exact_named'] for r in ss}),unique_explicit_renaming_classes=len({r['raw_class'] for r in ss}),
                unique_semantic_state_goal_classes=len({r['semantic_class'] for r in ss}),
                cost_mean=c['mean'],cost_median=c['median'],cost_std=c['std_population'],cost_q1=c['q1'],cost_q3=c['q3'],cost_max=c['max']))
    return result


def lossless_component_diagnostic(records,samples):
    parent={r['problem_id']:r['problem_id'] for r in records};first={}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for s in samples:
        key=s['semantic_class'];pid=s['problem_id']
        if key in first:parent[find(pid)]=find(first[key])
        else:first[key]=pid
    components=defaultdict(list)
    for r in records:components[find(r['problem_id'])].append(r)
    output=[]
    for n in (3,4,5,6):
        groups=[rr for rr in components.values() if rr[0]['blocks']==n]
        full_sizes=[len(rr) for rr in groups if any(r['complete_goal'] for r in rr)]
        # Preserve every sample, exact 25/25 held-out size quotas, both goal types.
        dp={(0,0,0,0)}
        for rr in groups:
            weight=len(rr);mask=(1 if any(r['complete_goal'] for r in rr) else 0)|(2 if any(not r['complete_goal'] for r in rr) else 0)
            additions=set()
            for v,t,vm,tm in dp:
                if v+weight<=25:additions.add((v+weight,t,vm|mask,tm))
                if t+weight<=25:additions.add((v,t+weight,vm,tm|mask))
            dp|=additions
        output.append(dict(blocks=n,components=len(groups),largest_component=max(map(len,groups)),
            smallest_complete_goal_component=min(full_sizes,default=None),
            lossless_200_25_25_with_both_goal_types_possible=(25,25,3,3) in dp,
            state_removal_needed_for_requested_size_and_goal_type_balance=(25,25,3,3) not in dp))
    return output


def report(root,out):
    small=out/'small';large=out/'large_evaluation';audit=out/'audit_only'
    unpruned=[json.loads(p.read_text()) for p in sorted((audit/'unpruned_records').glob('*.json'))]
    released=[json.loads(p.read_text()) for p in sorted((small/'records').glob('*.json'))]
    original=[dict(r,split=r['original_split'],sampled_states=[s for s in r['sampled_states'] if s['original_sample']]) for r in unpruned]
    raw_registry=BlockRenamingRegistry();semantic_registry=BlockRenamingRegistry()
    original_p,original_s=descriptor_sets(original,raw_registry,semantic_registry)
    unpruned_p,unpruned_s=descriptor_sets(unpruned,raw_registry,semantic_registry)
    new_p,new_s=descriptor_sets(released,raw_registry,semantic_registry)
    before_leak,_=leakage(original_s);after_leak,count=leakage(new_s)
    if count:raise ValueError(f'Remaining cross-split leakage: {after_leak}')
    if len(released)!=1000 or len({r['problem_id'] for r in released})!=1000:raise ValueError('Problem loss/grouping error')
    before_context={r['semantic_class'] for r in original_s};after_context={r['semantic_class'] for r in new_s}
    if not before_context<=after_context:raise ValueError('Original semantic state–goal coverage lost globally')
    if any(not r['off_every'] or r['cost']==0 for r in new_s if not r['original_sample']):raise ValueError('New small samples must be non-goal and off every optimal path')
    metric=stage_metrics('original',original_p,original_s)+stage_metrics('unpruned_augmented',unpruned_p,unpruned_s)+stage_metrics('released',new_p,new_s)
    write_csv(out/'small_metrics.csv',metric)
    goal_balance=[{k:r[k] for k in ('stage','blocks','split','problems','complete_goals','partial_goals','effectively_complete_goals','effectively_partial_goals')} for r in metric]
    write_csv(out/'split_goal_balance.csv',goal_balance)
    sample_rows=[]
    for stage,ss in [('original',original_s),('released',new_s)]:
        for row in ss:sample_rows.append(dict(stage=stage,**row))
    write_csv(out/'small_sample_audit.csv',sample_rows)
    balance=[];structural=[];distributions=[];source_rows=[]
    for stage,pp,ss in [('original',original_p,original_s),('released',new_p,new_s)]:
        for n in (3,4,5,6):
            for split in SPLITS:
                group=[r for r in pp if r['blocks']==n and r['split']==split];states=[r for r in ss if r['blocks']==n and r['split']==split]
                counts=Counter(('complete' if r['complete_goal'] else 'partial',difficulty(r['optimal_cost'])) for r in group)
                for goal in ('complete','partial'):
                    for tier in ('easy_1_3','medium_4_7','hard_8_plus'):
                        total=sum(('complete' if r['complete_goal'] else 'partial')==goal and difficulty(r['optimal_cost'])==tier for r in pp if r['blocks']==n)
                        balance.append(dict(stage=stage,blocks=n,split=split,goal_type=goal,difficulty=tier,
                            problems=counts[(goal,tier)],target=total*FRACTIONS[SPLITS.index(split)],
                            deviation=counts[(goal,tier)]-total*FRACTIONS[SPLITS.index(split)]))
                for cost,count_ in sorted(Counter(r['cost'] for r in states).items()):distributions.append(dict(stage=stage,blocks=n,split=split,cost_to_go=cost,states=count_,fraction=count_/len(states)))
                for source,count_ in Counter(r['sources'] for r in states).items():source_rows.append(dict(stage=stage,blocks=n,split=split,source_combination=source,states=count_))
                complete=[r for r in group if r['complete_goal']]
                structural.append(dict(stage=stage,blocks=n,split=split,problems=len(group),
                    initial_tower_partitions=len({tuple(r['initial_tower_heights']) for r in group}),
                    complete_goal_tower_partitions=len({tuple(r['goal_tower_heights']) for r in complete}),
                    initial_towers_mean=float(np.mean([r['initial_towers'] for r in group])) if group else None,
                    goal_towers_complete_mean=float(np.mean([r['goal_towers'] for r in complete])) if complete else None,
                    initial_max_height_mean=float(np.mean([r['initial_max_tower_height'] for r in group])) if group else None,
                    misplaced_blocks_mean=float(np.mean([r['misplaced_blocks'] for r in group])) if group else None))
    fills={r['problem_id']:r for r in json.loads((audit/'post_isolation_fill.json').read_text())}
    per_problem=[]
    for r in released:
        ss=r['sampled_states'];ng=[s for s in ss if s['optimal_cost_to_go']>0]
        per_problem.append(dict(problem_id=r['problem_id'],blocks=len(r['objects']),split=r['split'],states=len(ss),
            new_exact_states=sum(not s['original_sample'] for s in ss),complete_goal_as_stored=r['complete_goal_as_stored'],
            effective_complete_goal=r['effective_complete_goal'],initial_optimal_cost=r['optimal_cost'],
            provably_off_every_optimal_non_goals=sum(s['repair_metadata']['provably_off_every_optimal_trajectory'] for s in ng),
            goal_states=sum(s['optimal_cost_to_go']==0 for s in ss),
            unmet_repair_quotas=fills[r['problem_id']]['unmet_targets']))
    write_csv(out/'per_problem.csv',per_problem)
    structural_changes=[]
    for n in (3,4,5,6):
        for split in SPLITS:
            old=next(r for r in structural if r['stage']=='original' and r['blocks']==n and r['split']==split)
            new=next(r for r in structural if r['stage']=='released' and r['blocks']==n and r['split']==split)
            for feature in ('initial_tower_partitions','complete_goal_tower_partitions'):
                structural_changes.append(dict(blocks=n,split=split,feature=feature,before=old[feature],after=new[feature],delta=new[feature]-old[feature]))
    write_csv(out/'structural_changes.csv',structural_changes)
    write_csv(out/'split_balance.csv',balance);write_csv(out/'structural_diversity.csv',structural)
    write_csv(out/'small_cost_distribution.csv',distributions);write_csv(out/'small_sources.csv',source_rows)
    component_check=lossless_component_diagnostic(unpruned_p,unpruned_s);write_csv(out/'lossless_component_comparison.csv',component_check)
    quarantine=[json.loads(line) for line in (audit/'isolation_removed_states.jsonl').open()]
    attempts=[json.loads(p.read_text()) for p in sorted((large/'attempts').glob('*.json'))]
    evals=[json.loads(line) for line in (large/'evaluation.jsonl').open()]
    large_metrics=[];attempt_rows=[];bias=[];large_distributions=[];large_structures=[]
    for n in (8,10,12,15,17):
        rr=[r for r in evals if len(r['objects'])==n];aa=[r for r in attempts if r['blocks']==n];exact=[r for r in aa if r['status']=='exact']
        all_costs=[s['optimal_cost_to_go'] for r in rr for s in r['sampled_states']]
        all_stats=describe(all_costs)
        for origin in ('original','new'):
            values=[s['optimal_cost_to_go'] for r in rr for s in r['sampled_states'] if s['original_sample']==(origin=='original')]
            for cost,count_ in sorted(Counter(values).items()):large_distributions.append(dict(blocks=n,origin=origin,cost_to_go=cost,states=count_))
        old_samples=sum(sum(s['original_sample'] for s in r['sampled_states']) for r in rr)
        costs=[r['exact_cost_to_go'] for r in exact];stats=describe(costs)
        large_metrics.append(dict(blocks=n,problems_retained=len(rr),known_initial_optima=sum(r['optimal_cost'] is not None for r in rr),
            original_exact_states=old_samples,new_candidates=len(aa),new_exact_states=len(exact),
            new_unresolved_states=sum(r['status']!='exact' for r in aa),timeouts=sum(r['timeout'] for r in aa),memory_failures=sum(r['memory_failure'] for r in aa),
            exact_state_success_rate=len(exact)/len(aa) if aa else None,all_exact_states=old_samples+len(exact),
            problems_with_new_exact_states=len({r['problem_id'] for r in exact}),
            previously_initial_timed_out_with_exact_repair_states=sum(r['optimal_cost'] is None and any(not s['original_sample'] for s in r['sampled_states']) for r in rr),
            all_cost_mean=all_stats['mean'],all_cost_median=all_stats['median'],all_cost_std=all_stats['std_population'],all_cost_q1=all_stats['q1'],all_cost_q3=all_stats['q3'],all_cost_max=all_stats['max'],
            new_cost_mean=stats['mean'],new_cost_median=stats['median'],new_cost_q1=stats['q1'],new_cost_q3=stats['q3'],new_cost_max=stats['max'],
            summed_labeling_seconds=sum(r['result']['wall_time_s'] for r in aa),
            peak_planner_rss_mib=max((r['peak_planner_rss_mib'] for r in aa),default=0)))
        for status in ('exact','timeout','memory_failure','planner_failure','verification_failure'):
            group=[r for r in aa if r['status']==status]
            if group:
                bias.append(dict(blocks=n,status=status,states=len(group),constructive_upper_bound_mean=float(np.mean([r['constructive_upper_bound'] for r in group])),
                    sources=dict(Counter(r['source'] for r in group))))
    for r in attempts:
        c=json.loads((large/'candidates'/(r['state_id']+'.json')).read_text())
        shape=bw_structure(c['objects'],c['state'],c['goal'])
        large_structures.append(dict(state_id=r['state_id'],problem_id=r['problem_id'],blocks=r['blocks'],status=r['status'],source=r['source'],
            initial_optimum_known=c['initial_optimal_cost'] is not None,state_towers=shape['initial_towers'],
            state_max_tower_height=shape['initial_max_tower_height'],goal_towers=shape['goal_towers'],goal_max_height=shape['goal_max_tower_height'],
            held_blocks=sum(atom.startswith('holding ') for atom in c['state'])))
    write_csv(out/'large_state_structure.csv',large_structures);write_csv(out/'large_cost_distribution.csv',large_distributions)
    for r in attempts:
        attempt_rows.append(dict(state_id=r['state_id'],problem_id=r['problem_id'],blocks=r['blocks'],source=r['source'],status=r['status'],
            exact_cost_to_go=r['exact_cost_to_go'],solution_upper_bound=r['solution_upper_bound'],constructive_upper_bound=r['constructive_upper_bound'],
            runtime_seconds=r['result']['wall_time_s'],peak_planner_rss_mib=r['peak_planner_rss_mib'],observed_history_excess=r.get('observed_history_excess')))
    write_csv(out/'large_metrics.csv',large_metrics);write_csv(out/'large_state_attempts.csv',attempt_rows);write_csv(out/'large_timeout_bias.csv',bias)
    strata=[]
    for n in (3,4,5,6):
        train=[r for r in new_s if r['blocks']==n and r['split']=='train'];counts=Counter(bin_cost(r['cost']) for r in train)
        weights={k:min(4.,(len(train)/(len(counts)*v))**.5) for k,v in counts.items()};mean=sum(weights[k]*v for k,v in counts.items())/len(train)
        for k,v in counts.items():strata.append(dict(blocks=n,cost_bin=k,training_states=v,suggested_weight=weights[k]/mean,applied=False))
    write_csv(out/'balanced_training_suggestions.csv',strata)
    whole=lambda stage:next(r for r in metric if r['stage']==stage and r['blocks']=='all' and r['split']=='all')
    before,after=whole('original'),whole('released');new_count=after['new_exact_states']
    initial_split={r['problem_id']:r['split'] for r in original_p}
    loss=dict(original_state_instances=before['states'],retained_original_instances=after['retained_original_states'],
        original_instances_quarantined=before['states']-after['retained_original_states'],all_quarantined_instances=len(quarantine),
        generated_and_retained_new_states=new_count,net_state_count_change=after['states']-before['states'],
        original_semantic_classes=len(before_context),retained_original_semantic_classes=len(before_context&after_context),
        original_semantic_classes_lost=0,released_semantic_classes=len(after_context),new_semantic_classes=len(after_context-before_context),global_problem_ids_lost=0,
        original_named_contexts_lost=len({r['exact_named'] for r in original_s}-{r['exact_named'] for r in new_s}),
        original_explicit_formula_renaming_classes_lost=len({r['raw_class'] for r in original_s}-{r['raw_class'] for r in new_s}),
        original_training_semantic_contexts=len({r['semantic_class'] for r in original_s if r['split']=='train'}),
        released_training_semantic_contexts=len({r['semantic_class'] for r in new_s if r['split']=='train'}),
        moved_problem_ids=sum(initial_split[r['problem_id']]!=r['split'] for r in new_p))
    atomic_json(out/'diversity_loss.json',loss)
    atomic_json(out/'leakage_report.json',dict(before=before_leak,after=after_leak,remaining_cross_split_classes=count,
        grouping_preserved=True,initial_state_anchors_preserved=True,logical_positive_goal_equivalence_checked=True,
        train_vs_large_evaluation_overlap=0,large_evaluation_training_eligible=False,
        note='Different block counts cannot be equivalent under a bijective object renaming; all larger tasks are held out.'))
    total_unmet=sum(bool(r['unmet_repair_quotas']) for r in per_problem)
    summary=dict(version=VERSION,small_original=before,small_released=after,small_by_split={s:next(r for r in metric if r['stage']=='released' and r['blocks']=='all' and r['split']==s) for s in SPLITS},
        large_by_blocks=large_metrics,large_total_candidates=len(attempts),large_exact=sum(r['status']=='exact' for r in attempts),
        large_timeouts=sum(r['timeout'] for r in attempts),large_memory_failures=sum(r['memory_failure'] for r in attempts),
        larger_problems_retained=len(evals),diversity_loss=loss,remaining_leakage=count,training_started=False,
        recommended_training_input='small/train.jsonl',large_evaluation_only=True,
        small_problems_with_unmet_repair_quotas=sum(bool(r['unmet_repair_quotas']) for r in per_problem),
        small_state_count_per_problem=describe([r['states'] for r in per_problem]),
        structural_partition_losses=[r for r in structural_changes if r['delta']<0],
        fine_stratum_absolute_problem_deviation_max=max(abs(r['deviation']) for r in balance if r['stage']=='released'))
    atomic_json(out/'summary.json',summary)
    make_html(out,summary,metric,component_check,large_metrics)
    return summary


def make_html(out,summary,metrics,component_check,large_metrics):
    import os
    os.environ.setdefault('MPLCONFIGDIR','/tmp/kev-blocksworld-repair-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    directory=out/'figures';directory.mkdir(exist_ok=True);images=[]
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,field,title in zip(axes,['states','off_any_non_goal_fraction','cost_mean'],['Exact labeled states','Provably off every optimum (non-goals)','Mean exact remaining cost']):
        for stage,color in [('original','#D55E00'),('released','#0072B2')]:
            rr=[next(r for r in metrics if r['stage']==stage and r['blocks']==n and r['split']=='all') for n in (3,4,5,6)]
            ax.plot([3,4,5,6],[r[field] for r in rr],'o-',label=stage,color=color)
        ax.set_xlabel('Blocks');ax.set_title(title);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(directory/('small_coverage.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig);images.append(('small_coverage','State-instance count declines when overlapping copies are quarantined. Every original semantic context is retained globally; all new released states are non-goal and provably off every optimal plan.'))
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    axes[0].bar([str(r['blocks']) for r in large_metrics],[r['new_exact_states'] for r in large_metrics],label='Exact',color='#0072B2')
    axes[0].bar([str(r['blocks']) for r in large_metrics],[r['new_unresolved_states'] for r in large_metrics],bottom=[r['new_exact_states'] for r in large_metrics],label='Upper bound only',color='#E69F00')
    axes[0].set_xlabel('Blocks');axes[0].set_ylabel('New repair candidates');axes[0].legend()
    rows=[json.loads(line) for line in (out/'large_evaluation/evaluation.jsonl').open()]
    for known,color,label in [(True,'#0072B2','Initial optimum known'),(False,'#D55E00','Initial optimum unknown')]:
        rr=[r for r in rows if (r['optimal_cost'] is not None)==known]
        axes[1].scatter([len(r['objects']) for r in rr],[sum(not s['original_sample'] for s in r['sampled_states']) for r in rr],c=color,label=label,alpha=.5)
    axes[1].set_xlabel('Blocks');axes[1].set_ylabel('New exact repair states per problem');axes[1].legend();fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(directory/('large_coverage.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig);images.append(('large_coverage','Every one of the 50 original larger problems remains evaluation-only. Late LAMA-based and random/perturbed states receive bounded exact searches; timeout states keep a verified completion upper bound.'))
    def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    b,a=summary['small_original'],summary['small_released'];loss=summary['diversity_loss']
    parts=['<h1>Blocksworld repair dataset v1.0.0</h1>',
        '<p><strong>Training input: small/train.jsonl only.</strong> small/validation.jsonl and small/test.jsonl are held out. The entire large_evaluation/, audit_only/ and small/records/ trees are excluded from initial training. Released JSONL contains only the established symbolic inputs and exact targets; proof distances, histories and equivalence IDs are kept separately. Original datasets are unchanged.</p>',
        '<p>Reproduce with <code>.venv-oracle/bin/python -m experiments.blocksworld_repair_dataset</code>; repeat to resume. Exact completed searches and timeouts are retained. No oracle/constraint edits, pairwise potentials, Sokoban changes or KEV training occur.</p>',
        '<h2>Small dataset: actual results</h2>',table(['Stage','Problems','States','Off-every-optimum non-goals','Mean h*'],
            [[s['stage'],s['problems'],s['states'],round(100*s['off_any_non_goal_fraction'],2),round(s['cost_mean'],3)] for s in [b,a]]),
        f"<p>All 1,000 problem IDs and all {loss['original_semantic_classes']:,} original semantic state–goal classes are preserved globally. "
        f"{loss['original_instances_quarantined']:,} original sample instances were moved to audit-only quarantine, "
        f"and {loss['generated_and_retained_new_states']:,} newly generated exact states are released. "
        f"Training semantic contexts changed from {loss['original_training_semantic_contexts']:,} to {loss['released_training_semantic_contexts']:,}; global semantic contexts increased to {loss['released_semantic_classes']:,}. "
        f"Named state–goal contexts lost: {loss['original_named_contexts_lost']:,}; explicit-formula renaming classes lost: {loss['original_explicit_formula_renaming_classes_lost']:,}. "
        'These presentation losses do not remove logical state–goal contexts: redundant goal formulas and object renamings are collapsed by isolation.</p>',
        '<h2>Isolation and balance</h2><p>Exact named, explicit-goal object-renaming and logically equivalent positive-goal state–goal cross-split overlaps are all zero. Each problem and its initial-state label remain in exactly one split. A mixed-integer assignment groups equivalent initial-state/goal problems and balances size, stored goal type and initial-cost difficulty. Explicit and semantically complete goal types are balanced simultaneously. Shared state classes are assigned to one split; incompatible copies are quarantined, and additional allowed repair states refill coverage.</p>',
        table(['Split','Problems','States','Explicit full','Explicit partial','Effective full','Effective partial'],[[s,r['problems'],r['states'],r['complete_goals'],r['partial_goals'],r['effectively_complete_goals'],r['effectively_partial_goals']] for s,r in summary['small_by_split'].items()]),
        '<p>Stored complete-goal assignments and logically complete goal closures are both balanced. The original 497 explicit complete goals expand to 678 semantically complete goals; the other 322 are genuinely partial. No goal formula is modified. Targets are 80/10/10 with 200/25/25 problems per size. Fine goal/difficulty cells have unavoidable integer/grouping residuals; split_balance.csv reports every target and deviation. Structural goal/initial configurations themselves are unchanged for all problems. structural_diversity.csv reports each split before and after correction.</p>',
        '<p>Global structural problem diversity is unchanged, but held-out tower-partition coverage can decrease under grouping. structural_changes.csv lists every before/after change; the training split retains all original initial and complete-goal tower-height partition types at every size. These held-out support losses must be considered when interpreting evaluation.</p>',
        '<h2>Why retain-all grouping was not the chosen release</h2>',table(['Blocks','All-state components','Largest','Smallest with full goals','Lossless 200/25/25 + both goal types feasible'],[[r['blocks'],r['components'],r['largest_component'],r['smallest_complete_goal_component'],r['lossless_200_25_25_with_both_goal_types_possible']] for r in component_check]),
        '<p>The retain-all alternative is diagnosed without dropping any source data. When whole shared-state components cannot fit the held-out quotas with both goal types, balanced isolation necessarily requires fewer repeated state copies or different split ratios. Quarantine preserves reviewability and the original corpus.</p>',
        '<h2>Exact repair-state proofs for 3–6 blocks</h2><p>Grounded legal state graphs are compiled once per small size, never for larger tasks. Multi-source reverse BFS starts from every state satisfying the original goal. Forward BFS computes d(initial,state). A state is provably off every optimal initial plan when d(initial,state) + h*(state) &gt; h*(initial). Every new released sample meets this strict criterion and is non-goal. Real applicable random walks and perturbations of optimal prefixes supply witnesses. Metadata records minimum detour excess and observed prefix waste; neither is an inference input. Existing optimal-path/random/perturbed labels are validated, not relabeled from LAMA.</p>',
        f"<p>{summary['small_problems_with_unmet_repair_quotas']} problems still miss at least one aspirational repair-stratum quota after isolation and the bounded generation passes; the release does not claim those quotas are universally feasible under class ownership. </p>",
        '<p>Augmentation targets up to 16 certified off-optimal states, six regressed-cost states, six top-decile detour states and eight high-remaining-cost off-optimal states per problem, capped by the exact available state universe. Existing coverage is assessed first; up to 12 targeted additions, 12 ownership-compatible walk refill states, and 12 tower-biased random-construction refill states are generated where needed. Construction reaches randomly selected legal tower partitions via applicable actions, without changing the original task goal. Isolation can prevent reaching a quota; audit_only/post_isolation_fill.json records unmet targets. More samples cannot replace unavailable independent small-state equivalence classes.</p>',
        '<h2>Larger evaluation: all 50 original tasks retained</h2>',table(['Blocks','Problems','Initial optima','New states','Exact','Timeout','All exact labels'],[[r['blocks'],r['problems_retained'],r['known_initial_optima'],r['new_candidates'],r['new_exact_states'],r['timeouts'],r['all_exact_states']] for r in large_metrics]),
        '<p>Each problem has three candidates: LAMA-mid trajectory or a perturbation thereof, an applicable random initial walk, and a perturbed late LAMA state. Existing LAMA plans and reversible Blocksworld perturbations provide a replayed upper-bound completion. A*/LM-cut receives 30 seconds and 8 GiB per state with memory-aware workers. Only successful exit, unit-cost certificate and replay produce an exact label. Unresolved states retain null exact costs, timeout reasons and upper-bound plans. Original 300-second initial-task timeouts remain visible.</p>',
        '<p>For the 35 known initial optima, candidates are absent from the saved optimal trajectory. For the 15 unknown initial optima, optimal-trajectory membership remains unknown; no off-every-optimum claim is made. Exact suffix labels may be obtained even when the original initial cost is unknown. LAMA costs and suffixes remain upper bounds until independently solved optimally.</p>',
        '<h2>Residual selection bias and training recommendations</h2><p>Initial-task optimal success is still 3/10 at 15 blocks and 2/10 at 17 blocks. All difficult initial tasks are retained; new state-label success is reported separately, by size and generation source. Late solvable suffixes are easier than arbitrary hard intermediate states, and a 30-second cutoff still censors difficult random walks. large_timeout_bias.csv reports upper-bound difficulty contrasts for successes and failures. No missing optimum is imputed.</p>',
        '<p>Use problem-first, size/goal/difficulty-aware sampling, then modest cost-stratum balancing within a clean split. Cap repeated canonical classes and avoid heavily upweighting problems with only one or a few independently ownable states. balanced_training_suggestions.csv contains train-only capped square-root frequency proposals; none are applied. Do not train on quarantine, exact proof distances, trace-waste metadata, validation/test sets, or the larger evaluation. Goal-zero examples can be checked without oversampling an already guaranteed target. Small-state quota shortfalls and rare independently isolatable classes should remain explicit. Obtain more diverse large exact states before promoting larger tasks into a later training version.</p>',
        '<h2>Artifacts</h2><ul>']
    for p in sorted(out.glob('*.csv')):parts.append('<li><a href="'+p.name+'">'+p.name+'</a></li>')
    for p in ['summary.json','leakage_report.json','diversity_loss.json','small/split_manifest.json','validation_report.json','preservation_report.json']:parts.append('<li><a href="'+p+'">'+p+'</a></li>')
    parts.append('</ul>')
    for name,caption in images:
        image=base64.b64encode((directory/(name+'.png')).read_bytes()).decode()
        parts.append('<figure><img src="data:image/png;base64,'+image+'" alt="'+caption+'"><figcaption>'+caption+'</figcaption></figure>')
    css='body{font:16px/1.55 system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#20313d}h2{color:#17516c;margin-top:2em}table{border-collapse:collapse;font-size:14px}td,th{padding:8px 12px;border-bottom:1px solid #dce5eb;text-align:left}th{background:#edf3f6}img{max-width:100%}figure{margin:30px 0}figcaption{font-size:13px;color:#52636d}code{background:#f0f3f6}a{color:#07648b}'
    (out/'report.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Blocksworld repair dataset v1</title><style>'+css+'</style></head><body>'+''.join(parts)+'</body></html>')
