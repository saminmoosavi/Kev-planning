"""HTML/PDF narrative, summary tables and static plot packaging."""
import base64
from collections import Counter
import html
import json
import math
import re
from pathlib import Path
import textwrap
import numpy as np
from .dataset_distribution import COHORTS,SPLITS,SOURCES,write_json
from .dataset_distribution_plots import figures,setup,TITLES
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def presentation_key(row):
    return (list(COHORTS).index(row['cohort']),tuple(map(int,re.findall(r'\d+',str(row['size'])))) or (999,),
            list(SPLITS+('all',)).index(row.get('split','all')))


def number(value,digits=2):
    if value is None:return '—'
    if isinstance(value,bool):return 'yes' if value else 'no'
    if isinstance(value,(int,np.integer)):return f'{int(value):,}'
    if isinstance(value,(float,np.floating)):
        return f'{value:,.{digits}f}'
    if isinstance(value,(list,tuple)):return ', '.join(map(str,value))
    return {'blocksworld_small':'BW 3–6','blocksworld_large_exact':'BW 8–17','sokoban':'Sokoban',
        'optimal_plan_length':'Initial optimum','cost_to_go':'h*','normalized_cost_to_go':'h* / initial h*',
        'perturbed_optimal':'Perturbed','optimal':'Optimal','random':'Random'}.get(str(value),str(value))


def percent(value):return '—' if value is None else f'{100*value:.2f}%'


def find(tables,name,cohort,size='all',split='all',**filters):
    return next(r for r in tables[name] if r.get('cohort')==cohort and r.get('size')==size and r.get('split')==split
                and all(r.get(k)==v for k,v in filters.items()))


def overlap(tables,cohort,entity,mode,left='train',right='test',size='all'):
    return next(r for r in tables['cross_split_overlap'] if r['cohort']==cohort and r['size']==size and
                r['entity']==entity and r['equivalence']==mode and r['left_split']==left and r['right_split']==right)


def html_table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(number(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def narrative_pages(pdf,title,paragraphs):
    lines=[]
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(paragraph,width=102,break_long_words=False));lines.append('')
    for start in range(0,len(lines),53):
        fig=plt.figure(figsize=(8.27,11.69))
        fig.text(.075,.95,title if not start else title+' (continued)',fontsize=15,weight='bold',va='top')
        fig.text(.075,.90,'\n'.join(lines[start:start+53]),fontsize=9.2,va='top',linespacing=1.45)
        fig.text(.075,.035,f'Read-only analysis • 30 November 2026 • page {pdf.get_pagecount()+1}',fontsize=8,color='.4')
        pdf.savefig(fig);plt.close(fig)


def table_pages(pdf,title,headers,rows,caption=''):
    for start in range(0,max(1,len(rows)),26):
        rr=rows[start:start+26]
        fig,ax=plt.subplots(figsize=(11.69,8.27));ax.axis('off')
        ax.set_title(title+(f' — rows {start+1}–{min(start+26,len(rows))}' if len(rows)>26 else ''),fontsize=14,pad=20)
        formatted=[[number(v) for v in row] for row in rr]
        wrapped=['\n'.join(textwrap.wrap(h,width=18)) for h in headers]
        widths=[max(max((len(str(row[j])) for row in formatted),default=3),max(map(len,wrapped[j].split('\n')))) for j in range(len(headers))]
        total=sum(widths);widths=[w/total for w in widths]
        table=ax.table(cellText=formatted or [['—']*len(headers)],colLabels=wrapped,colWidths=widths,cellLoc='center',loc='upper center')
        table.auto_set_font_size(False);table.set_fontsize(7.8);table.scale(1,1.5)
        for (i,j),cell in table.get_celld().items():
            cell.set_edgecolor('white')
            if i==0:cell.set_facecolor('#1F4E65');cell.get_text().set_color('white');cell.get_text().set_weight('bold')
            else:cell.set_facecolor('#F0F4F6' if i%2 else '#FAFBFC')
        if caption:fig.text(.06,.09,'\n'.join(textwrap.wrap(caption,width=145)),fontsize=8,va='top')
        fig.text(.06,.035,f'Read-only analysis • page {pdf.get_pagecount()+1}',fontsize=8,color='.4')
        fig.tight_layout(rect=(.03,.15,.97,.95));pdf.savefig(fig);plt.close(fig)


def make_report(out,problems,samples,tables,quality,conflicts,iso):
    setup()
    totals={};recommendations=[];findings=[]
    for cohort in COHORTS:
        c=find(tables,'composition',cohort);cov=find(tables,'difficulty',cohort,metric='coverage')
        plan=find(tables,'difficulty',cohort,metric='optimal_plan_length');ctg=find(tables,'difficulty',cohort,metric='cost_to_go')
        ratio=find(tables,'difficulty',cohort,metric='normalized_cost_to_go')
        named=overlap(tables,cohort,'state_goal','named');equiv=overlap(tables,cohort,'state_goal','equivalent')
        peq=overlap(tables,cohort,'problem','equivalent')
        pp=[r for r in problems if r['cohort']==cohort];ss=[r for r in samples if r['cohort']==cohort]
        totals[cohort]=dict(composition=c,coverage=cov,optimal_plan_length=plan,cost_to_go=ctg,normalized_cost_to_go=ratio,
            train_test_named_state_goal_overlap=named,train_test_equivalent_state_goal_overlap=equiv,
            train_test_equivalent_problem_overlap=peq,
            unique_equivalent_problems=len({r['problem_equivalent_key'] for r in pp}),
            unique_named_states=len({r['state_named_key'] for r in ss}),
            unique_named_state_goal_pairs=len({r['state_goal_named_key'] for r in ss}),
            unique_equivalent_state_goal_pairs=len({r['state_goal_equivalent_key'] for r in ss}),
            multi_source_state_fraction=sum(r['source_count']>1 for r in ss)/len(ss),
            mean_saved_trajectory_coverage=float(np.mean([r['saved_trajectory_coverage'] for r in pp])),
            source_memberships={source:find(tables,'source_composition',cohort,source=source) for source in SOURCES})
        findings.append(f"{TITLES[cohort]}: {c['problems']:,} unique IDs and {c['sampled_states']:,} exact labels; "
            f"{c['complete_goals']:,} complete explicit goals and {c['partial_goals']:,} partial goals. These collapse to {c['unique_equivalent_problems']:,} distinct problem classes under the tested renamings/symmetries. "
            f"Initial optimal costs have mean {plan['mean']:.2f}, median {plan['median']:.2f}, Q1–Q3 {plan['q1']:.2f}–{plan['q3']:.2f}, "
            f"population SD {plan['std_population']:.2f}, maximum {plan['max']:.0f}. Sampled h* has mean {ctg['mean']:.2f}, "
            f"median {ctg['median']:.2f}, Q1–Q3 {ctg['q1']:.2f}–{ctg['q3']:.2f}, population SD {ctg['std_population']:.2f}, maximum {ctg['max']:.0f}.")
        findings.append(f"{TITLES[cohort]}: goal states are {percent(cov['goal_state_fraction'])} of samples; "
            f"{percent(cov['goal_states_with_zero_cost_fraction'])} of sampled goal states have zero cost. "
            f"{percent(cov['close_to_goal_including_goal_fraction'])} of all states have h* <= 3, and "
            f"{percent(cov['near_non_goal_fraction'])} of non-goals have h* in 1–3. "
            f"{percent(cov['exceeds_initial_cost_fraction'])} have greater remaining cost than the initial optimum; "
            f"{percent(cov['off_saved_optimal_trajectory_fraction'])} are off the one saved optimal trajectory. "
            f"The maximum normalized remaining cost is {ratio['max']:.2f}.")
    small=totals['blocksworld_small'];sk=totals['sokoban'];large=totals['blocksworld_large_exact']
    bn=small['train_test_named_state_goal_overlap'];be=small['train_test_equivalent_state_goal_overlap']
    recommendations.append(dict(priority='P0',topic='Prevent Blocksworld evaluation leakage',evidence=
        f"{percent(bn['right_affected_fraction'])} of base Blocksworld test states have a named state–goal match in training; "
        f"{percent(be['right_affected_fraction'])} match under exact object renaming. "
        f"{small['train_test_equivalent_problem_overlap']['right_records_affected']} test problems have renamed-equivalent training problems. The larger supplement also has {percent(large['train_test_equivalent_state_goal_overlap']['right_affected_fraction'])} equivalent test state–goal overlap with training.",
        action='Create a new versioned evaluation split before fine-tuning, grouping equivalent problems and checking state–goal overlaps after sampling. Use leakage_components.csv to assess connected components; strict isolation may require dropping overlaps or new held-out goals. Keep current datasets unchanged.'))
    sn=sk['train_test_named_state_goal_overlap'];se=sk['train_test_equivalent_state_goal_overlap'];geo=overlap(tables,'sokoban','problem','geometry_d4')
    translated=overlap(tables,'sokoban','problem','geometry_lattice')
    recommendations.append(dict(priority='P0' if se['right_records_affected'] else 'P1',topic='Retain and extend Sokoban geometry grouping',
        evidence=f"Sokoban test state–goal overlaps: {percent(sn['right_affected_fraction'])} named and {percent(se['right_affected_fraction'])} after D4/translation; train/test shared floor classes: {geo['shared_classes']} under D4 and {translated['shared_classes']} after translation normalization.",
        action='Preserve geometry-owned splits and recheck D4, translations, goals, and sampled states whenever extending the dataset. Distinct box counts on the same layout must remain grouped.'))
    recommendations.append(dict(priority='P0',topic='Add verified repair-like states at larger sizes',evidence=
        f"All {large['composition']['sampled_states']} larger Blocksworld states lie on saved optimal trajectories; random and perturbed source memberships are zero. Remaining cost never exceeds its initial optimum.",
        action='The larger supplement is suitable for on-trajectory diagnostics, not sufficient repair supervision. Collect validated off-path/backtracking states around the existing large tasks and certify costs independently; never treat LAMA solution or suffix costs as exact labels. No collection is performed in this analysis.'))
    a15=[r for r in tables['large_attempts'] if r['size']==15];a17=[r for r in tables['large_attempts'] if r['size']==17]
    solved15=[r for r in a15 if r['solved']];solved17=[r for r in a17 if r['solved']]
    recommendations.append(dict(priority='P0',topic='Correct larger-problem survivorship bias',
        evidence=f"Only {len(solved15)}/10 15-block and {len(solved17)}/10 17-block problems received exact labels. Solved initial tower counts are {sorted(r['initial_towers'] for r in solved15)} and {sorted(r['initial_towers'] for r in solved17)}, respectively; all solved 17-block goals have eight towers. At 15 blocks, solved goal maximum heights average 5.33 versus 11.00 for timeouts; at 17 blocks, 4.50 versus 10.50. These are observed associations, not causal estimates.",
        action='Obtain exact-label coverage of currently missing initial/goal tower combinations before using large-size accuracy as a generalization claim. Keep all 50 attempts in evaluation summaries and report solved-subset coverage. Upweighting the existing few tasks cannot replace missing structural configurations.'))
    dead=find(tables,'deadlocks','sokoban')
    recommendations.append(dict(priority='P0',topic='Separate deadlock detection from finite-cost regression',
        evidence=f"Saved exhaustive Sokoban validation marks {dead['audited_deadlock_states']:,}/{dead['audited_reachable_states']:,} reachable states ({percent(dead['audited_deadlock_frequency'])}) as deadlocks, while the {dead['finite_cost_labels']:,} finite-label samples contain none.",
        action='For repair use, retain certified deadlocks as a separate unsolvability/rejection task or evaluation stratum. Do not assign deadlocks a finite h* or silently discard them from repair success evaluation. Invalid LLM states also require explicit validation; neither dataset supplies a measured distribution of LLM-invalid states.'))
    recommendations.append(dict(priority='P1',topic='Use balanced, problem-aware training batches',
        evidence=f"h* <= 3 fractions are {percent(small['coverage']['close_to_goal_including_goal_fraction'])} for small Blocksworld, {percent(sk['coverage']['close_to_goal_including_goal_fraction'])} for Sokoban and {percent(large['coverage']['close_to_goal_including_goal_fraction'])} for the large supplement. Sokoban goal states alone occupy {percent(sk['coverage']['goal_state_fraction'])}. Sample counts vary across problems and sources overlap.",
        action='After fixing splits, sample domain/size and problems before sampling states; monitor goal, 1–3, 4–9, 10–19 and 20+ cost strata separately. Compare capped square-root inverse-frequency loss weights on a clean validation set. suggested_cost_weights.csv contains illustrative train-only stratum weights; none were applied. Avoid duplicating multiply tagged states and avoid extreme weights on the two 17-block tasks. For a heuristic head with goal-zero enforced by construction, goal labels provide no remaining-cost learning signal; retain them as guarantee checks without oversampling them.'))
    recommendations.append(dict(priority='P1',topic='Expand the held-out structural envelope',
        evidence='The base Blocksworld sizes are 3–6; the supplement has 8, 10, 12, 15 and 17 blocks, all complete goals. Sokoban has only 5x5/one box, 5x5/two boxes, 6x6/two boxes and 6x6/three boxes; all boxes have target assignments and the robot goal is unspecified.',
        action='Use fresh held-out sizes, tower-height/goal-structure combinations, larger grids and box counts, and intended partial-goal variants to test extrapolation. Prioritize new structural cases over more copies of saturated small states. Do not infer generalization to new sizes or LLM error types from this dataset alone.'))
    recommendations.append(dict(priority='P1',topic='Measure actual LLM-repair histories before claiming repair coverage',
        evidence=f"Base Blocksworld has {percent(small['coverage']['off_saved_optimal_trajectory_fraction'])} off-saved-path samples and Sokoban has {percent(sk['coverage']['off_saved_optimal_trajectory_fraction'])}; source tags alone do not record wasted actions or shortest initial-to-state distances.",
        action='Collect a held-out repair evaluation set with LLM action histories, illegal-action categories, deadlocks and known solution-status provenance. Off one saved path can still be on an alternative optimal path; normalized remaining cost is not a path-suboptimality ratio.'))
    methodology=[
        'Scope: canonical dataset-1000 (1,000 Blocksworld problems, 3–6 blocks), sokoban-1000 (1,000 Sokoban problems), and blocksworld-scalability (35 optimally solved larger Blocksworld problems). Pilots, fallback checks and invalid preliminary runs are inventoried separately and are not pooled as independent training data.',
        'Unit costs: every legal action costs one, including walking in Sokoban. Exact labels are the existing verified finite labels. Saved plans are replayed and goal/cost consistency is checked; no new plans, labels, or complete state graphs are generated. Existing Sokoban exhaustive-validation metadata provides deadlock denominators for all 1,000 problems; generation-only coverage for 988 problems is also reported.',
        'Composition counts are given for every cohort, problem size and train/validation/test split, including empty groups. Predicate/action ranges are per problem; totals sum across problems, not unique symbols across the whole corpus. Sokoban action counts include geometry-compatible moves and pushes, matching the constraint-layer action universe, not all syntactic PDDL bindings.',
        'Difficulty tables include population standard deviation (ddof=0), linear-interpolated quartiles, median, mean, minimum, maximum, p90 and p95. Initial optimal cost is problem-weighted; cost-to-go is state-weighted. Close-to-goal means h* <= 3 including goals; a separate fraction covers h*=1..3 among non-goals. Normalized cost is h*(sample)/h*(initial), not an executed-plan cost ratio.',
        'Goal completeness: a Blocksworld goal is complete when the stored positive atoms form a valid full arrangement under the existing structural validator. Partial goals can imply additional facts; no hidden full goal towers are invented. For partial goals, only explicitly required chain fragments and support-goal misplaced blocks are reported. Sokoban fully specifies all box target cells but does not specify the robot location, so it is a partial full-state goal.',
        'Sokoban accessibility distinguishes total floor cells from robot-reachable cells without moving boxes. Robot-to-box floor distances ignore boxes as blockers; approach/push-position distances use free-cell walking. Box-to-target distances are minimum assignments over interchangeable boxes using Manhattan or static floor distances. These descriptors are not optimal planning costs.',
        'Sampling sources are overlapping memberships. Membership percentages can sum above 100%; fractional attribution allocates one unit across a state’s tags, and source-combination counts are also saved. Source-conditional cost distributions include multiply tagged states in each source; they are not independent samples.',
        'Block renaming equivalence uses exact colored directed graph isomorphism on state/initial and explicit goal relations. Weisfeiler–Lehman hashes only block candidates; VF2 verifies every equivalence match. Unary attributes, on-relations and handempty presence are preserved. State-only equivalence reduces legal configurations to tower-height multisets and holding status. Logical equivalence of different redundant goal formulas is not exhaustively decided, so semantic leakage may exceed these measured formula-preserving matches.',
        'Sokoban equivalence preserves walls/floor graph, robot, unlabeled boxes and goals under all eight square rotations/reflections. An additional lattice-normalized test allows translations and removal of irrelevant wall padding, even across grid sizes. Connected floor geometry is checked; this captures the intended spatial symmetries and induced cell/direction renamings, not arbitrary redesigns of the puzzle.',
        'Leakage is measured separately for exact problems, states, and state–goal pairs, both named and equivalent. Cross-split affected fractions count sample occurrences, not only shared unique classes. A repeated state with a different goal does not by itself imply label leakage. Within-split repeated states across different problems are distinguished from illegal duplicate samples inside a single problem.',
        'Large-problem selection bias compares all 50 original generated tasks against the 35 optimal successes. LAMA-first costs are only upper-bound difficulty descriptors and never enter exact-label difficulty distributions. Cliff’s delta is descriptive for these small selected samples; no population-significance claim or independent-state p-value is made.',
        'Reproduction: .venv-oracle/bin/python -m experiments.dataset_distribution --out NEW_OUTPUT_DIRECTORY runs the analysis; --render-only rebuilds plots and prose from saved CSV/JSON after checking input hashes. Seven helper tests verify exact renaming, spatial symmetries, partial-goal handling, provenance accounting, state-versus-goal leakage distinctions, size ordering and CSV round trips. The final artifact audit is saved as validation_report.json.',
        'Training status: this report does not change datasets, splits, oracle/constraint code, or train KEV. Proposed stratum weights are analysis artifacts only. Input SHA-256 snapshots and a post-run preservation check cover canonical data, plans, attempts, supporting oracle results, pilot exports and existing dataset implementations.'
    ]
    summary=dict(analysis_date='2026-11-30',problems=len(problems),exact_labels=len(samples),cohorts=totals,
        quality_issues=len(quality),state_goal_label_conflicts=len(conflicts),isomorphism=iso,
        larger_generated_problems=len(tables['large_attempts']),larger_optimal_successes=sum(r['solved'] for r in tables['large_attempts']),
        recommendations=recommendations,readiness='Resolve measured leakage and repair-distribution gaps before KEV fine-tuning',
        no_training_performed=True,no_datasets_modified=True)
    comp_headers=['Cohort','Size','Split','Problems named / equiv','States','Pred. range','Actions range','Full / partial goals']
    comp_rows=[[r['cohort'],r['size'],r['split'],f"{r['unique_named_problems']} / {r['unique_equivalent_problems']}",r['sampled_states'],
                f"{r['predicates_min']}–{r['predicates_max']}" if r['problems'] else '—',
                f"{r['actions_min']}–{r['actions_max']}" if r['problems'] else '—',
                f"{r['complete_goals']} / {r['partial_goals']}"]
               for r in sorted(tables['composition'],key=presentation_key) if r['size']!='all' and r['split']!='all']
    diff_headers=['Cohort','Size','Metric','N','Mean','Median','SD','Q1','Q3','Max']
    diff_rows=[[r['cohort'],r['size'],r['metric'],r['count'],r['mean'],r['median'],r['std_population'],r['q1'],r['q3'],r['max']]
        for r in sorted(tables['difficulty'],key=presentation_key) if r['size']!='all' and r['split']=='all' and r['metric'] in ('optimal_plan_length','cost_to_go','normalized_cost_to_go')]
    source_headers=['Cohort','Source','Memberships','Membership %','Fractional credit %','Mean h*','h* > initial %']
    source_rows=[]
    for cohort in COHORTS:
        for source_name in SOURCES:
            r=find(tables,'source_composition',cohort,source=source_name)
            dist=next((v for v in tables['source_cost_statistics'] if v['cohort']==cohort and v['size']=='all' and v['split']=='all' and v['source']==source_name),None)
            source_rows.append([cohort,source_name,r['membership_count'],percent(r['membership_fraction']),percent(r['fractional_credit_fraction']),dist['mean'] if dist else None,percent(dist['exceeds_initial_cost_fraction']) if dist else '—'])
    leak_headers=['Cohort','Entity','Equivalence','Shared classes','Test records affected','Test overlap %']
    leak_rows=[]
    for cohort in COHORTS:
        for entity in ('problem','state','state_goal'):
            for mode in ('named','equivalent'):
                r=overlap(tables,cohort,entity,mode)
                leak_rows.append([cohort,entity,mode,r['shared_classes'],r['right_records_affected'],percent(r['right_affected_fraction'])])
    bias_headers=['Blocks','Status','Problems','Initial towers mean','Goal towers mean','Max initial height mean','LAMA upper bound mean']
    bias_rows=[[r['size'],r['status'],r['problems'],r['initial_towers_mean'],r['goal_towers_mean'],r['initial_max_tower_height_mean'],r['lama_cost_upper_bound_mean']]
               for r in tables['timeout_bias_summary'] if r['status']!='memory_failure']
    coverage_headers=['Cohort','Goal states %','Goals with h*=0 %','h* <= 3 %','Off saved path %','h* > initial %','Max normalized h*']
    coverage_rows=[[cohort,percent(r['coverage']['goal_state_fraction']),percent(r['coverage']['goal_states_with_zero_cost_fraction']),
                    percent(r['coverage']['close_to_goal_including_goal_fraction']),percent(r['coverage']['off_saved_optimal_trajectory_fraction']),
                    percent(r['coverage']['exceeds_initial_cost_fraction']),r['normalized_cost_to_go']['max']] for cohort,r in totals.items()]
    bw_headers=['Cohort','Blocks','Initial towers mean','Goal towers mean','Initial max height','Goal max height','Unmet support blocks','Initial partitions / possible']
    bw_rows=[]
    sk_headers=['Configuration','Problems','D4 layouts','Floor cells mean','Obstacles mean','Robot-box distance','Box-target distance','Deadlocks %']
    sk_rows=[]
    for r in sorted(tables['structural_configuration_coverage'],key=presentation_key):
        if r['domain']=='blocksworld':
            bw_rows.append([r['cohort'],r['size'],r['initial_towers_mean'],r['complete_goal_towers_mean'],
                r['initial_max_height_mean'],r['complete_goal_max_height_mean'],r['misplaced_support_goal_blocks_mean'],
                f"{r['initial_tower_height_partitions']} / {r['possible_tower_height_partitions']}"])
        else:
            dd=find(tables,'deadlocks','sokoban',size=r['size'])
            sk_rows.append([r['size'],r['problems'],r['unique_floor_layouts_d4'],r['floor_cells_mean'],r['obstacles_mean'],
                r['robot_box_floor_distance_min_mean'],r['box_target_assignment_floor_distance_mean'],percent(dd['audited_deadlock_frequency'])])
    components=[]
    for cohort in COHORTS:
        rr=[r for r in tables['leakage_components'] if r['cohort']==cohort]
        components.append(f"{TITLES[cohort]} has {len(rr)} connected problem components under shared equivalent sampled state–goal pairs; the largest contains {max(r['problems'] for r in rr)} problems, and {sum(r['problems'] for r in rr if r['cross_split'])} problems belong to components spanning splits.")
    findings.extend(components)
    summary['structural_configuration_coverage']=tables['structural_configuration_coverage']
    with PdfPages(out/'distribution_report.pdf',metadata={'Title':'Planning datasets: distribution, leakage and training readiness',
                  'Author':'Dataset audit','Subject':'Read-only analysis before KEV fine-tuning'}) as pdf:
        narrative_pages(pdf,'Dataset distribution and training readiness',[
            'Read-only analysis, 30 November 2026. Canonical totals: 2,035 problems and 90,013 exact finite cost-to-go labels. Larger Blocksworld includes 35 optimal successes from 50 generated tasks. No KEV training was started.',
            f"Integrity checks: {len(quality)} recorded state/goal/duplicate quality issues and {len(conflicts)} inconsistent state–goal label classes. All saved original plans were replayed. Input preservation is checked separately after report generation.",
            *findings])
        narrative_pages(pdf,'Recommendations supported by measured data',[r['priority']+' — '+r['topic']+'. Evidence: '+r['evidence']+' Recommendation: '+r['action'] for r in recommendations])
        narrative_pages(pdf,'Definitions, methods and limitations',methodology)
        for cohort in COHORTS:table_pages(pdf,TITLES[cohort]+' — composition',comp_headers,[r for r in comp_rows if r[0]==cohort],
            'Goal completeness refers to the explicit complete state; Sokoban has all box targets but an unspecified robot. Full tables with means/totals and all-group rows are in composition.csv.')
        for metric in ('optimal_plan_length','cost_to_go','normalized_cost_to_go'):
            table_pages(pdf,metric.replace('_',' ').title(),diff_headers,[r for r in diff_rows if r[2]==metric],
                'SD is population standard deviation. Exact cost distributions exclude all LAMA upper bounds and deadlocks.')
        table_pages(pdf,'Goal and repair-state coverage',coverage_headers,coverage_rows)
        table_pages(pdf,'Sampling-source memberships',source_headers,source_rows,'Membership percentages overlap; fractional credit percentages sum to 100% within a cohort.')
        table_pages(pdf,'Blocksworld structural summary',bw_headers,bw_rows,'Goal means use complete goals only. Partition counts are unlabeled table-tower height patterns, not probabilities under the generator.')
        table_pages(pdf,'Sokoban structural summary',sk_headers,sk_rows,'Distances are geometric descriptors; deadlock fractions use existing exhaustive-validation metadata.')
        table_pages(pdf,'Train/test overlap',leak_headers,leak_rows,'State-only overlap ignores goals and is not by itself value-label leakage. Equivalent BW uses exact object renaming; Sokoban uses D4 plus translation.')
        table_pages(pdf,'Larger Blocksworld solver selection',bias_headers,bias_rows,'Timeouts have no exact initial optimal cost. LAMA costs in this table are verified solution upper bounds only.')
        figure_list=figures(out,pdf,problems,samples,tables)
    body=['<h1>Planning dataset distribution and training readiness</h1>',
        '<p class="subtitle">Read-only analysis · 30 November 2026 · 2,035 problems · 90,013 exact labels</p>',
        '<p><strong>Recommendation: resolve measured leakage and repair-distribution gaps before KEV fine-tuning.</strong> No datasets, splits, oracle or constraint code were changed and no training was started.</p>',
        '<p><a href="distribution_report.pdf">Download the publication PDF report</a> · <a href="analysis_summary.json">Summary JSON</a> · <a href="statistics.json">All aggregate statistics</a> · <a href="input_manifest.json">Input hashes and definitions</a> · <a href="validation_report.json">Artifact audit</a></p>',
        '<h2>Measured findings</h2>']
    body+=['<p>'+html.escape(t)+'</p>' for t in findings]
    body+=['<h2>Recommendations</h2>']
    for r in recommendations:body+=['<h3>'+html.escape(r['priority']+' · '+r['topic'])+'</h3>','<p><strong>Evidence:</strong> '+html.escape(r['evidence'])+'</p>','<p>'+html.escape(r['action'])+'</p>']
    for title,headers,rows in [('Composition by size and split',comp_headers,comp_rows),('Difficulty summary',diff_headers,diff_rows),
        ('Goal and repair coverage',coverage_headers,coverage_rows),('Source memberships',source_headers,source_rows),
        ('Blocksworld structural summary',bw_headers,bw_rows),('Sokoban structural summary',sk_headers,sk_rows),
        ('Train/test leakage',leak_headers,leak_rows),('Larger-task selection bias',bias_headers,bias_rows)]:
        body+=['<h2>'+title+'</h2>','<div class="tablewrap">'+html_table(headers,rows)+'</div>']
    body+=['<h2>Publication figures</h2>']
    for fig in figure_list:
        image=base64.b64encode((out/fig['path']).read_bytes()).decode()
        body+=['<figure><img alt="'+html.escape(fig['caption'])+'" src="data:image/png;base64,'+image+'"><figcaption>'+html.escape(fig['caption'])+
               ' <a href="figures/'+fig['name']+'.pdf">Vector PDF</a> · <a href="figures/'+fig['name']+'.svg">Editable SVG</a></figcaption></figure>']
    body+=['<h2>Methods and limitations</h2>']+['<p>'+html.escape(p)+'</p>' for p in methodology]
    body+=['<h2>Machine-readable outputs</h2><ul>']
    for path in sorted(out.glob('*.csv')):body+=['<li><a href="'+path.name+'">'+path.name+'</a></li>']
    body+=['</ul><p>See preservation_report.json for the final content-hash check. No source file is rewritten by this analysis.</p>']
    css='body{max-width:1200px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui,sans-serif;color:#20313d}h1,h2,h3{line-height:1.25}h2{margin-top:2.2em;color:#17516c}.subtitle{color:#566875}.tablewrap{overflow-x:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{padding:7px 10px;border-bottom:1px solid #dbe3e8;text-align:left}th{background:#edf3f6}tr:nth-child(even){background:#fafcfd}img{max-width:100%;height:auto}figure{margin:2em 0}figcaption{font-size:14px;color:#465965}a{color:#07648b}@media print{body{font-size:10pt}h2{break-after:avoid}figure{break-inside:avoid}}'
    (out/'report.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Planning dataset distribution analysis</title><style>'+css+'</style></head><body>'+''.join(body)+'</body></html>')
    write_json(out/'figure_index.json',figure_list)
    summary['figures']=len(figure_list);summary['report_files']=['report.html','distribution_report.pdf'];summary['csv_files']=len(list(out.glob('*.csv')))
    return summary


def load_csv_rows(path):
    import csv
    rows=[]
    text_fields={'domain','cohort','size','split','problem_id','sources','label_method','goal_semantics'}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            result={}
            for key,value in row.items():
                if value=='':result[key]=None
                elif key in text_fields or key.endswith('_key'):result[key]=value
                elif value in ('True','False'):result[key]=value=='True'
                elif value.startswith(('[','{')):result[key]=json.loads(value)
                else:
                    try:result[key]=int(value)
                    except ValueError:
                        try:result[key]=float(value)
                        except ValueError:result[key]=value
            rows.append(result)
    return rows
