"""Static publication figures for the read-only distribution report."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/kev-distribution-mpl-cache')
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from .dataset_distribution import COHORTS, SOURCES, PALETTE, SPLITS

TITLES={'blocksworld_small':'Blocksworld, 3–6 blocks','blocksworld_large_exact':'Blocksworld, 8–17 blocks','sokoban':'Sokoban'}
LABELS={'optimal':'Optimal','perturbed_optimal':'Perturbed','random':'Random'}


def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
        'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
        'grid.alpha':.2,'savefig.dpi':300,'figure.dpi':110})


def size_order(rows):
    return sorted({r['size'] for r in rows},key=lambda s:tuple(map(int,s.replace('box','').replace('x','-').split('-'))))


def box(ax,data,labels,colors=None):
    usable=[(i,np.asarray(values,dtype=float)) for i,values in enumerate(data) if len(values)]
    if not usable:
        ax.text(.5,.5,'No observations',transform=ax.transAxes,ha='center');return
    b=ax.boxplot([v for _,v in usable],positions=[i+1 for i,_ in usable],patch_artist=True,widths=.6,
        flierprops=dict(marker='.',markersize=2,alpha=.25),medianprops=dict(color='black',linewidth=1.1))
    for patch,(i,_) in zip(b['boxes'],usable):patch.set_facecolor((colors or PALETTE)[i%len(colors or PALETTE)]);patch.set_alpha(.65)
    ax.set_xticks(range(1,len(labels)+1),labels);ax.grid(axis='y')


def figures(out,pdf,problems,samples,tables):
    setup();saved=[];cohorts=list(COHORTS)
    def save(name,fig,caption):
        fig.suptitle(caption.split('. ')[0],fontsize=12,y=1.015)
        fig.tight_layout()
        for ext in ('pdf','svg','png'):fig.savefig(out/'figures'/f'{name}.{ext}',bbox_inches='tight')
        pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        saved.append(dict(name=name,caption=caption,path=f'figures/{name}.png'))
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    for col,cohort in enumerate(cohorts):
        pp=[r for r in problems if r['cohort']==cohort];ss=[r for r in samples if r['cohort']==cohort];sizes=size_order(pp)
        for row,(rr,field,ylabel) in enumerate(((pp,'optimal_plan_length','Problems (%)'),(ss,'cost_to_go','States (%)'))):
            ax=axes[row,col]
            for i,size in enumerate(sizes):
                values=[r[field] for r in rr if r['size']==size]
                if not values:continue
                bins=np.arange(-.5,max(r[field] for r in rr)+1.5,1)
                ax.hist(values,bins=bins,weights=np.ones(len(values))*100/len(values),histtype='step',color=PALETTE[i],label=size,linewidth=1.3)
            ax.set_title(TITLES[cohort]);ax.set_xlabel('Initial optimal plan length' if row==0 else 'Exact cost-to-go')
            ax.set_ylabel(ylabel);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis='y');ax.legend(title='Size')
    save('01_difficulty_histograms',fig,'Optimal planning difficulty and exact remaining-cost distributions. Each size curve is normalized to 100%; original problems appear once in the upper row and sampled states once in the lower row.')
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    for col,cohort in enumerate(cohorts):
        pp=[r for r in problems if r['cohort']==cohort];ss=[r for r in samples if r['cohort']==cohort];sizes=size_order(pp)
        for row,(rr,field) in enumerate(((pp,'optimal_plan_length'),(ss,'cost_to_go'))):
            ax=axes[row,col];box(ax,[[r[field] for r in rr if r['size']==size] for size in sizes],sizes)
            ax.set_title(TITLES[cohort]);ax.set_ylabel('Initial optimal plan length' if row==0 else 'Exact cost-to-go');ax.set_xlabel('Problem size')
            if cohort=='sokoban':ax.tick_params(axis='x',rotation=20)
    save('02_difficulty_boxplots',fig,'Difficulty by problem size. Boxes show Q1–Q3 with medians; whiskers extend to 1.5 IQR and points show outliers. Larger Blocksworld includes only optimally solved cases.')
    fig,axes=plt.subplots(1,3,figsize=(12.3,3.5))
    for ax,cohort in zip(axes,cohorts):
        rr=[r for r in samples if r['cohort']==cohort];v=np.asarray([r['normalized_cost_to_go'] for r in rr]);maximum=v.max()
        ax.hist(np.log1p(v),bins=35,weights=np.ones(len(v))*100/len(v),color=PALETTE[cohorts.index(cohort)],alpha=.8)
        ticks=[t for t in (0,.25,.5,1,2,4,8,16,32,64) if t<=max(1,maximum)]
        ax.set_xticks(np.log1p(ticks),[str(t) for t in ticks]);ax.axvline(np.log(2),color='black',linestyle='--',linewidth=1)
        ax.set_title(TITLES[cohort]);ax.set_xlabel('h*(state) / h*(initial), log(1 + ratio) spacing');ax.set_ylabel('States (%)');ax.grid(axis='y')
        ax.text(.97,.94,f'Above initial: {100*np.mean(v>1):.1f}%\nMaximum: {maximum:.2f}',transform=ax.transAxes,ha='right',va='top',fontsize=8)
    save('03_normalized_cost',fig,'Remaining cost relative to initial optimal cost. All ratios are retained; log(1 + ratio) spacing makes the tail visible. A ratio above one means more remaining work than at the initial state, not a measured path-suboptimality gap.')
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    for col,cohort in enumerate(cohorts):
        ss=[r for r in samples if r['cohort']==cohort];sizes=size_order(ss);bottom=np.zeros(len(sizes))
        for i,source in enumerate(SOURCES):
            vals=[]
            for size in sizes:
                rr=[r for r in ss if r['size']==size]
                vals.append(100*sum(1/r['source_count'] for r in rr if source in r['sources'].split('+'))/len(rr))
            axes[0,col].bar(sizes,vals,bottom=bottom,color=PALETTE[i],label=LABELS[source]);bottom+=vals
        axes[0,col].set_ylim(0,100);axes[0,col].set_ylabel('Fractional provenance credit (%)');axes[0,col].set_title(TITLES[cohort]);axes[0,col].legend()
        box(axes[1,col],[[r['cost_to_go'] for r in ss if source in r['sources'].split('+')] for source in SOURCES],[LABELS[s] for s in SOURCES])
        axes[1,col].set_ylabel('Exact cost-to-go');axes[1,col].set_xlabel('Source membership (overlaps allowed)')
        if cohort=='sokoban':axes[0,col].tick_params(axis='x',rotation=20)
    save('04_sampling_sources',fig,'State provenance and source-conditional cost distributions. Upper bars divide each state equally across its source tags and sum to 100%; lower boxes include a multiply tagged state in every applicable source.')
    bw=[r for r in problems if r['cohort']=='blocksworld_small'];sizes=size_order(bw)
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    fields=[('initial_towers','Initial towers'),('goal_towers','Goal towers (complete goals only)'),
        ('initial_max_tower_height','Maximum initial tower height'),('goal_max_tower_height','Maximum goal height (complete goals only)'),
        ('misplaced_blocks','Unmet support-goal blocks'),('initially_satisfied_goal_fraction','Initially satisfied goal fraction')]
    for ax,(field,label) in zip(axes.flat,fields):
        box(ax,[[r[field] for r in bw if r['size']==size and r.get(field) is not None] for size in sizes],sizes)
        ax.set_xlabel('Blocks');ax.set_ylabel(label)
    save('05_blocksworld_structure',fig,'Blocksworld structural diversity in the base dataset. Missing final tower structures for partial goals are not inferred. Misplaced blocks count only blocks whose explicitly specified support goal is unsatisfied.')
    sk=[r for r in problems if r['cohort']=='sokoban'];sizes=size_order(sk)
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    fields=[('accessible_floor_cells','Floor cells'),('obstacle_fraction','Obstacle fraction'),
        ('initial_robot_box_floor_distance_min','Robot → nearest box, floor distance'),
        ('initial_box_target_assignment_floor_distance','Minimum box → target assignment distance'),
        ('initial_robot_reachable_without_pushing','Robot-reachable cells without pushing')]
    for ax,(field,label) in zip(list(axes.flat)[:5],fields):
        box(ax,[[r[field] for r in sk if r['size']==size] for size in sizes],sizes);ax.set_ylabel(label);ax.tick_params(axis='x',rotation=20)
    dd=[next(r for r in tables['deadlocks'] if r['size']==size and r['split']=='all') for size in sizes]
    axes[1,2].bar(sizes,[100*r['audited_deadlock_frequency'] for r in dd],color=PALETTE[:4]);axes[1,2].set_ylim(0,100)
    axes[1,2].set_ylabel('Audited reachable deadlocks (%)');axes[1,2].tick_params(axis='x',rotation=20)
    save('06_sokoban_structure',fig,'Sokoban geometry, initial distances and deadlocks. Floor distances ignore pushes and other boxes; box-to-target distance uses minimum assignment over interchangeable boxes. Deadlock rates use previously saved exhaustive-validation metadata, not new enumeration.')
    attempts=tables['large_attempts'];fig,axes=plt.subplots(2,3,figsize=(12.3,6.5));ns=sorted({r['size'] for r in attempts})
    axes[0,0].bar([str(n) for n in ns],[100*np.mean([r['solved'] for r in attempts if r['size']==n]) for n in ns],color=PALETTE)
    axes[0,0].set_ylim(0,105);axes[0,0].set_ylabel('Optimal solver success (%)');axes[0,0].set_xlabel('Blocks')
    rng=np.random.default_rng(42)
    for ax,(field,label) in zip(list(axes.flat)[1:],[('initial_towers','Initial towers'),('goal_towers','Goal towers'),
        ('initial_max_tower_height','Maximum initial tower height'),('misplaced_block_fraction','Misplaced block fraction'),
        ('lama_cost_upper_bound','LAMA solution cost: upper bound')]):
        for solved,color,marker,name in [(True,PALETTE[0],'o','Solved optimally'),(False,PALETTE[4],'x','Timed out')]:
            rr=[r for r in attempts if r['solved']==solved]
            ax.scatter([r['size']+rng.uniform(-.18,.18) for r in rr],[r[field] for r in rr],c=color,marker=marker,s=25,label=name,alpha=.75)
        ax.set_xticks(ns);ax.set_xlabel('Blocks');ax.set_ylabel(label);ax.grid(axis='y')
    axes[0,1].legend(loc='best',fontsize=7)
    save('07_large_timeout_bias',fig,'Selection bias in the 50-problem larger Blocksworld experiment. All generated problems are shown; only optimal successes supply exact labels. LAMA solution costs are displayed strictly as upper bounds.')
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    for col,cohort in enumerate(cohorts):
        ss=[r for r in samples if r['cohort']==cohort]
        for row,field in enumerate(('state_goal_named_key','state_goal_equivalent_key')):
            bysplit={sp:[r for r in ss if r['split']==sp] for sp in SPLITS};counts={sp:Counter(r[field] for r in bysplit[sp]) for sp in SPLITS}
            matrix=np.zeros((3,3))
            for i,left in enumerate(SPLITS):
                for j,right in enumerate(SPLITS):
                    if not bysplit[left]:matrix[i,j]=np.nan
                    elif i==j:matrix[i,j]=100*sum(v for v in counts[left].values() if v>1)/len(bysplit[left])
                    else:matrix[i,j]=100*sum(v for k,v in counts[left].items() if k in counts[right])/len(bysplit[left])
            ax=axes[row,col];ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues')
            for i in range(3):
                for j in range(3):ax.text(j,i,'—' if np.isnan(matrix[i,j]) else f'{matrix[i,j]:.1f}%',ha='center',va='center',color='white' if matrix[i,j]>55 else 'black',fontsize=9)
            ax.set_xticks(range(3),['Train','Val','Test']);ax.set_yticks(range(3),['Train','Val','Test']);ax.set_title(TITLES[cohort]+('\nNamed state–goal' if row==0 else '\nEquivalent state–goal'))
            ax.set_xlabel('Matching split');ax.set_ylabel('Affected split')
    save('08_split_leakage',fig,'Repeated state–goal coverage within and across splits. Off-diagonals are the percentage of row-split samples with a match in the column split; diagonals count samples in repeated within-split classes. Equivalence uses exact block renaming or Sokoban D4 plus translation.')
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    for col,cohort in enumerate(cohorts):
        ss=[r for r in samples if r['cohort']==cohort];sizes=size_order(ss)
        for field,color,label in [('cost_exceeds_initial',PALETTE[4],'h* > initial h*'),('off',PALETTE[0],'Off saved optimal path')]:
            values=[100*np.mean([r['cost_exceeds_initial'] if field!='off' else not r['on_saved_optimal_trajectory'] for r in ss if r['size']==size]) for size in sizes]
            axes[0,col].plot(sizes,values,'o-',color=color,label=label)
        axes[0,col].set_ylim(-2,102);axes[0,col].set_title(TITLES[cohort]);axes[0,col].set_ylabel('State coverage (%)');axes[0,col].legend()
        bottom=np.zeros(len(sizes))
        for lower,upper,color,label in [(0,0,PALETTE[2],'Goal'),(1,3,PALETTE[0],'1–3'),(4,9,PALETTE[1],'4–9'),(10,19,PALETTE[3],'10–19'),(20,10**9,PALETTE[4],'20+')]:
            values=[100*np.mean([lower<=r['cost_to_go']<=upper for r in ss if r['size']==size]) for size in sizes]
            axes[1,col].bar(sizes,values,bottom=bottom,color=color,label=label);bottom+=values
        axes[1,col].set_ylabel('Cost-to-go strata (%)');axes[1,col].set_ylim(0,100);axes[1,col].legend(ncol=2,fontsize=6)
        if cohort=='sokoban':
            for row in range(2):axes[row,col].tick_params(axis='x',rotation=20)
    save('09_repair_state_coverage',fig,'Coverage relevant to plan repair. Being off one saved optimal trajectory does not prove inefficiency because alternative optimal paths can exist; remaining cost above the initial optimum is a stronger regression proxy, not a measured history cost.')
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.5))
    for col,cohort in enumerate(cohorts):
        pp=[r for r in problems if r['cohort']==cohort];ss=[r for r in samples if r['cohort']==cohort];sizes=size_order(pp)
        for row,rr in enumerate((pp,ss)):
            bottom=np.zeros(len(sizes))
            for i,split in enumerate(SPLITS):
                values=[sum(r['size']==size and r['split']==split for r in rr) for size in sizes]
                axes[row,col].bar(sizes,values,bottom=bottom,color=PALETTE[i],label=split);bottom+=values
            axes[row,col].set_title(TITLES[cohort]);axes[row,col].set_ylabel('Problems' if row==0 else 'Sampled states');axes[row,col].legend()
            if cohort=='sokoban':axes[row,col].tick_params(axis='x',rotation=20)
    save('10_split_composition',fig,'Dataset composition by size and split. Problem counts and state counts are separate weighting units; pilots and preliminary experiments are excluded from these pooled totals.')
    return saved
