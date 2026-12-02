#!/usr/bin/env python3
"""Independent CPU-only optimization of per-predicate score logits.

This is NOT a KEV trainer. It never constructs/imports KEV, loads a checkpoint,
reads oracle weights, or writes into the existing pipeline. It reuses the
existing potential layer and cost-to-go loss. Trials are vectorized within each
problem, but each has a distinct [P,9] Parameter and independent Adam state.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from planning_dataset import blocks
from planning_dataset.constraints import blocksworld_layer, PotentialOutput
from planning_dataset.potential_training import (LEVELS, load_split, balanced_subset,
    features, potential_loss)
from train_potential import mean_stats

TOLERANCE=1e-7


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(1024*1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':')).encode()


def protected_snapshot(repo,output,kev_root=None):
    """Read-only hashes, including original data/oracles/configs/checkpoints."""
    repo,output=Path(repo).resolve(),Path(output).resolve()
    roots=[repo/name for name in ('planning_dataset','configs','experiments','tests',
        'deployment','blocksworld-repair-v1','potential-runs') if (repo/name).exists()]
    if kev_root and Path(kev_root).exists():
        roots.append(Path(kev_root).resolve())
    excluded={'.git','__pycache__','.venv','.venv-oracle','node_modules','.pytest_cache','.mypy_cache'}
    files=set()
    for root in roots:
        for directory,dirs,names in os.walk(root):
            base=Path(directory)
            dirs[:]=sorted(d for d in dirs if d not in excluded and not (base/d).is_symlink()
                and (base/d).resolve()!=output)
            if base==output or output in base.parents:
                dirs[:]=[]
                continue
            for name in names:
                path=base/name
                if path.is_file() and not path.is_symlink() and path.suffix not in ('.pyc','.pyo'):
                    files.add(path.resolve())
    for pattern in ('*.py','*.md','requirements*.txt'):
        for path in repo.glob(pattern):
            if path.name!='direct_logit_optimization.py' and path.is_file():
                files.add(path.resolve())
    return {str(path):sha256(path) for path in sorted(files)}


def verify_snapshot(before,after):
    changed=[p for p in before if p not in after or before[p]!=after[p]]
    added=sorted(set(after)-set(before))
    return dict(unchanged=not changed and not added,protected_files=len(before),
        changed_or_deleted=changed,added_protected_files=added)


@dataclass(frozen=True)
class Trial:
    initialization:str
    seed:int
    lr:float

    @property
    def name(self):
        return f'{self.initialization}-seed{self.seed}-lr{self.lr:g}'


def initial_logits(predicates,trial):
    if trial.initialization=='zero':
        return torch.zeros((predicates,len(LEVELS)),dtype=torch.float32)
    if trial.initialization!='random':
        raise ValueError('Unknown initialization')
    generator=torch.Generator(device='cpu').manual_seed(trial.seed)
    return torch.randn((predicates,len(LEVELS)),generator=generator,dtype=torch.float32)


def expected_weights(logits):
    # Exactly the KEV wrapper path: FP32 softmax, differentiable FP64 expectation.
    z=logits.float()
    return z.softmax(-1).double() @ z.new_tensor(LEVELS).double()


def trial_output(output,index):
    return PotentialOutput(output.weights[index],output.scale[index],output.goal_lower_bound[index],
        output.raw_heuristic[index],output.heuristic[index],None)


def trial_losses(output,labels,alpha):
    return [potential_loss(trial_output(output,i),labels,alpha) for i in range(len(output.weights))]


def compile_problem(problem):
    layer=blocksworld_layer(problem.record)
    x=features(problem.states,problem.predicates)
    actions=blocks.actions(problem.record['objects'])
    sources=[]
    targets=[]
    for i,state in enumerate(problem.states):
        for action in actions:
            if action.pre<=state:
                sources.append(i)
                targets.append(action.apply(state))
    target_x=features(targets,problem.predicates) if targets else torch.empty((0,len(problem.predicates)),dtype=torch.float64)
    return layer,x,torch.tensor(sources,dtype=torch.long),target_x


def diagnostics(problem,layer,x,sources,target_x,logits,grad_norms,alpha):
    """Metrics use the same sampled-state and one-step edge scope as overfit."""
    with torch.no_grad():
        raw_weights=expected_weights(logits)
        output=layer(raw_weights,x)
        components=trial_losses(output,problem.labels,alpha)
        h=output.heuristic
        y=problem.labels
        non=y>0
        error=h-y
        probabilities=logits.float().softmax(-1)
        entropy=-(probabilities*probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()).sum(-1).mean(-1)
        successor=layer(raw_weights,target_x).heuristic if len(sources) else None
        results=[]
        for i,(total,primary,aux) in enumerate(components):
            row=dict(primary_loss=float(primary),auxiliary_loss=float(aux),total_loss=float(total),
                mae=float(error[i].abs().mean()),rmse=float(error[i].square().mean().sqrt()),
                tightness=float((h[i,non]/y[non]).mean()) if non.any() else None,
                zero_non_goal_frequency=float((h[i,non]<=TOLERANCE).double().mean()) if non.any() else None,
                admissibility_violations=int((error[i]>TOLERANCE).sum()),
                consistency_violations=int((h[i,sources]>1+successor[i]+TOLERANCE).sum()) if len(sources) else 0,
                goal_state_violations=int((h[i,~non]>TOLERANCE).sum()),consistency_edges=len(sources),
                gradient_norm=float(grad_norms[i]),softmax_entropy_nats=float(entropy[i]),
                normalized_softmax_entropy=float(entropy[i]/math.log(len(LEVELS))),
                weight_saturation_frequency=float((raw_weights[i].abs()>=.95*8).double().mean()),
                probability_saturation_frequency=float((probabilities[i].amax(-1)>=.99).double().mean()),
                normalization_scale=float(output.scale[i]),raw_weight_abs_max=float(raw_weights[i].abs().max()),
                normalized_weight_abs_max=float(output.weights[i].abs().max()),
                raw_weight_min=float(raw_weights[i].min()),raw_weight_max=float(raw_weights[i].max()))
            if not all(math.isfinite(v) for v in row.values() if v is not None):
                raise ValueError('Non-finite diagnostic')
            if any(row[key] for key in ('admissibility_violations','consistency_violations','goal_state_violations')):
                raise ValueError(f'Constraint violation: {problem.record["problem_id"]}: {row}')
            results.append(row)
    return results,output,raw_weights


def fit_problem(problem,trials,steps,curve_every,alpha):
    layer,x,sources,target_x=compile_problem(problem)
    parameters=[torch.nn.Parameter(initial_logits(len(problem.predicates),trial)) for trial in trials]
    optimizer=torch.optim.Adam([{'params':[parameter],'lr':trial.lr} for parameter,trial in zip(parameters,trials)])
    best_losses=torch.full((len(trials),),float('inf'),dtype=torch.float64)
    best_steps=torch.zeros(len(trials),dtype=torch.long)
    best_logits=torch.empty((len(trials),len(problem.predicates),len(LEVELS)),dtype=torch.float32)
    maximum_gradients=torch.zeros(len(trials),dtype=torch.float64)
    curves=[]
    started=time.perf_counter()
    final_rows=None
    for step in range(steps+1):
        optimizer.zero_grad(set_to_none=True)
        logits=torch.stack(parameters)
        output=layer(expected_weights(logits),x)
        components=trial_losses(output,problem.labels,alpha)
        losses=torch.stack([values[0] for values in components])
        # Summation preserves each independent trial's actual loss gradient.
        # Averaging across trials would silently alter Adam's epsilon scaling.
        losses.sum().backward()
        gradients=torch.stack([parameter.grad.double().norm() for parameter in parameters])
        if not torch.isfinite(losses).all() or not torch.isfinite(gradients).all():
            raise ValueError('Non-finite optimization loss/gradient')
        maximum_gradients=torch.maximum(maximum_gradients,gradients.detach())
        with torch.no_grad():
            improved=losses.detach()<best_losses
            best_losses[improved]=losses.detach()[improved]
            best_steps[improved]=step
            best_logits[improved]=logits.detach()[improved]
        if step%curve_every==0 or step==steps:
            rows,_,_=diagnostics(problem,layer,x,sources,target_x,logits.detach(),gradients,alpha)
            elapsed=time.perf_counter()-started
            for trial,row in zip(trials,rows):
                curves.append(dict(problem_id=problem.record['problem_id'],trial=trial.name,
                    initialization=trial.initialization,seed=trial.seed,lr=trial.lr,step=step,
                    shared_problem_runtime_seconds=elapsed,**row))
            if step==steps:
                final_rows=rows
        if step<steps:
            optimizer.step()
    runtime=time.perf_counter()-started
    final_logits=torch.stack([parameter.detach() for parameter in parameters])
    best_logits_for_grad=best_logits.clone().requires_grad_()
    best_output=layer(expected_weights(best_logits_for_grad),x)
    best_parts=trial_losses(best_output,problem.labels,alpha)
    torch.stack([values[0] for values in best_parts]).sum().backward()
    best_grad=best_logits_for_grad.grad.double().flatten(1).norm(dim=1)
    best_rows,best_output,best_weights=diagnostics(problem,layer,x,sources,target_x,best_logits,best_grad,alpha)
    final_output=layer(expected_weights(final_logits),x)
    records=[]
    state_rows=[]
    for i,trial in enumerate(trials):
        # Descriptive convergence: relative change of smoothed total loss in
        # the last 250 steps; no early stopping and no claim of global optimality.
        series=[r for r in curves if r['trial']==trial.name]
        tail=[r['total_loss'] for r in series if r['step']>=max(0,steps-250)]
        tail_improvement=(tail[0]-tail[-1])/max(abs(tail[0]),1e-12)
        plateau=(max(tail)-min(tail))/max(abs(tail[0]),1e-12)<.001
        record=dict(problem_id=problem.record['problem_id'],blocks=len(problem.record['objects']),
            predicates=len(problem.predicates),states=len(problem.states),non_goal_states=int((problem.labels>0).sum()),
            trial=trial.name,initialization=trial.initialization,seed=trial.seed,lr=trial.lr,steps=steps,
            best_step=int(best_steps[i]),maximum_gradient_norm=float(maximum_gradients[i]),
            last_250_steps_relative_improvement=tail_improvement,plateau_last_250_steps=plateau,
            shared_problem_runtime_seconds=runtime,amortized_trial_runtime_seconds=runtime/len(trials),
            **{'final_'+key:value for key,value in final_rows[i].items()},
            **{'best_'+key:value for key,value in best_rows[i].items()})
        records.append(record)
        for j,state in enumerate(problem.states):
            state_rows.append(dict(problem_id=problem.record['problem_id'],state_index=j,trial=trial.name,
                h_star=float(problem.labels[j]),best_heuristic=float(best_output.heuristic[i,j]),
                final_heuristic=float(final_output.heuristic[i,j]),best_raw_heuristic=float(best_output.raw_heuristic[i,j])))
    return records,curves,state_rows,dict(final_logits=final_logits.numpy(),best_logits=best_logits.numpy(),
        best_steps=best_steps.numpy(),best_raw_weights=best_weights.numpy()),runtime


def write_csv(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_records(records,trials):
    result=[]
    for trial in trials:
        selected=[r for r in records if r['trial']==trial.name]
        entry=dict(trial=trial.name,initialization=trial.initialization,seed=trial.seed,lr=trial.lr,
            problems=len(selected),steps=selected[0]['steps'],
            plateau_problems=sum(r['plateau_last_250_steps'] for r in selected),
            mean_best_step=sum(r['best_step'] for r in selected)/len(selected),
            mean_last_250_steps_relative_improvement=sum(r['last_250_steps_relative_improvement'] for r in selected)/len(selected))
        for stage in ('final','best'):
            metrics=[{k.removeprefix(stage+'_'):v for k,v in r.items() if k.startswith(stage+'_')} for r in selected]
            entry.update({stage+'_'+k:v for k,v in mean_stats(metrics).items()})
        result.append(entry)
    return result


def aggregate_curves(curves,trials):
    result=[]
    steps=sorted({r['step'] for r in curves})
    metric_keys=[k for k in curves[0] if k not in ('problem_id','trial','initialization','seed','lr','step','shared_problem_runtime_seconds')]
    groups={}
    for row in curves:
        groups.setdefault((row['trial'],row['step']),[]).append(row)
    for trial in trials:
        for step in steps:
            rows=groups[(trial.name,step)]
            metrics=mean_stats([{k:r[k] for k in metric_keys} for r in rows])
            result.append(dict(trial=trial.name,initialization=trial.initialization,seed=trial.seed,lr=trial.lr,
                step=step,problems=len(rows),**metrics))
    return result


def plot_curves(output,curves,reference):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=[('primary_loss','Primary MSE'),('auxiliary_loss','Auxiliary loss'),('total_loss','Total loss'),
        ('tightness','Tightness'),('mae','MAE'),('rmse','Mean per-problem RMSE')]
    diagnostic=[('gradient_norm','Logit gradient L2 norm'),('softmax_entropy_nats','Entropy (nats)'),
        ('weight_saturation_frequency','Raw weights |w| >= 7.6'),('probability_saturation_frequency','Max probability >= 0.99'),
        ('normalization_scale','Normalization scale'),('raw_weight_abs_max','Mean per-problem max |w|')]
    for name,metrics in [('convergence',panels),('diagnostics',diagnostic)]:
        figure,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
        for axis,(metric,title) in zip(axes.flat,metrics):
            for init in sorted({r['initialization'] for r in curves}):
                for lr,color in zip(sorted({r['lr'] for r in curves}),['#2563eb','#d97706','#059669']):
                    group=[r for r in curves if r['initialization']==init and r['lr']==lr]
                    steps=sorted({r['step'] for r in group})
                    values=np.array([[r[metric] for r in group if r['step']==step] for step in steps],dtype=float)
                    axis.plot(steps,values.mean(1),color=color,linestyle='-' if init=='zero' else '--',label=f'{init}, lr={lr:g}')
                    axis.fill_between(steps,values.min(1),values.max(1),color=color,alpha=.10)
            if metric in reference:
                axis.axhline(reference[metric],color='black',linestyle=':',linewidth=1,label='Bounded LP reference')
            if metric=='gradient_norm':
                axis.set_yscale('symlog',linthresh=1e-6)
            axis.set_title(title)
            axis.set_xlabel('Adam updates per problem')
            axis.grid(alpha=.2)
        axes.flat[0].legend(fontsize=7)
        figure.suptitle('Independent logits: seed mean and min/max bands; equal-problem averages')
        figure.savefig(output/(name+'.png'),dpi=160)
        figure.savefig(output/(name+'.pdf'))
        plt.close(figure)


def load_problems(dataset,oracle_dir):
    oracle=Path(oracle_dir)
    ids=json.loads((oracle/'training_problem_ids.json').read_text())
    if len(ids)!=10 or len(set(ids))!=10:
        raise ValueError('Expected the exact ten unique bounded-oracle problems')
    selected=balanced_subset(load_split(dataset,'train'),10)
    if [p.record['problem_id'] for p in selected]!=ids:
        raise ValueError('Oracle and training selection differ')
    preflight=json.loads((oracle/'preflight.json').read_text())
    expected={r['problem_id']:r for r in preflight['problems']}
    checks=[]
    for p in selected:
        reference=expected[p.record['problem_id']]
        for key,value in [('sampled_states_sha256',p.record['sampled_states']),('grounded_predicates_sha256',p.predicates)]:
            if hashlib.sha256(canonical(value)).hexdigest()!=reference[key]:
                raise ValueError('Sample/predicate identity differs from bounded oracle')
        layer,x,sources,targets=compile_problem(p)
        if len(layer.action_costs)!=reference['actions'] or tuple(layer.predicates)!=p.predicates:
            raise ValueError('Constraint compilation/order mismatch')
        checks.append(dict(problem_id=p.record['problem_id'],states=len(p.states),non_goal_states=int((p.labels>0).sum()),
            predicates=len(p.predicates),actions=len(layer.action_costs),consistency_edges=len(sources),
            sampled_states_sha256=reference['sampled_states_sha256'],grounded_predicates_sha256=reference['grounded_predicates_sha256']))
    return selected,checks


def report(output,summary):
    best=min(summary['runs'],key=lambda r:r['best_total_loss'])
    lines=['# Independent direct logit optimization','',
        'This CPU-only diagnostic optimizes independent predicate logits, not KEV parameters. No KEV import, backbone, pretrained checkpoint, oracle weight supervision or pipeline changes are involved.','',
        f"The sweep ran {len(summary['runs'])} settings on each of ten problems: initializations {summary['settings']['initializations']}, seeds {summary['settings']['seeds']}, learning rates {summary['settings']['learning_rates']}, and {summary['settings']['steps']} Adam updates per problem. Random logits use N(0,1); each learning rate receives the same starting tensor for a given seed/problem. Zero initialization is deterministic, so its seed repetitions are reproducibility checks.",'',
        'Each trial has a distinct [predicates,9] FP32 trainable Parameter and independent Adam moments. Trials within a problem share vectorized constraint evaluation for efficiency. Their unchanged losses are summed for backward, so neither their gradients nor Adam epsilon semantics are rescaled by the number of trials. Parameters never share values, gradients, optimizer moments or supervision.','',
        'Weights are exactly softmax(logits.float()).double() @ levels.double(), levels [-8,-4,-2,-1,0,1,2,4,8]. Existing blocksworld_layer and potential_loss are imported without changes. Adam uses its default betas/epsilon, no weight decay, no clipping, no scheduler and no early stopping. Only original exact cost-to-go labels supervise updates.','',
        'Problem IDs, sampled-state ordering/hashes, predicate ordering, actions and one-step successor scope match the saved bounded-oracle experiment. There are 284 evaluated states, 276 non-goals, 8 goals, and 764 consistency edges per setting. Macro aggregation is identical to overfit: each problem contributes equally; violation and edge counts are summed. RMSE is mean per-problem RMSE.','',
        'Curve points include initial step 0 and each 25 updates through 2000 by default. Gradient norms are un-clipped L2 norms with respect to each problem\'s logits at the same recorded parameter state. Entropy is mean per-predicate Shannon entropy in nats (maximum ln(9)); normalized entropy divides by ln(9). Weight saturation is the fraction of raw expected weights with |w| >=7.6. Probability saturation is the fraction of predicate distributions whose maximum probability is at least .99. Normalization scales come directly from the unchanged layer. Every curve checkpoint, final state and selected-best state is checked for empirical violations. These checks complement the layer guarantees; they are not exhaustive checks of every optimizer iterate.','',
        'Best states are chosen independently per problem by lowest combined training loss over all 2001 evaluated iterates. Thus best-step macro metrics may combine different steps across problems; final-step macro metrics always use step 2000. All best states are selected using exact cost-to-go loss only. LP scalar metrics are read only after optimization for reporting/plotting, and oracle weight values are never loaded. Oracle weight files are only hashed as opaque bytes for the immutability audit.','',
        'Convergence is descriptive: a problem is labeled plateaued when the sampled total-loss range over the last 250 steps is below 0.1% of its loss at the start of that window. This is not a proof of an optimum. Relative tail improvement and best steps are also recorded.','',
        '| Initialization | Seed | LR | Final MSE | Best MSE | Best total | Best tightness | Plateau problems |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['runs']:
        lines.append(f"| {r['initialization']} | {r['seed']} | {r['lr']:g} | {r['final_primary_loss']:.6f} | {r['best_primary_loss']:.6f} | {r['best_total_loss']:.6f} | {r['best_tightness']:.6f} | {r['plateau_problems']} |")
    lines += ['',f"Lowest best-state macro total loss: {best['trial']}, total {best['best_total_loss']:.9g}, primary {best['best_primary_loss']:.9g}, tightness {best['best_tightness']:.9g}.",'',
        f"The bounded LP reference has primary MSE {summary['bounded_oracle_reference']['primary_loss']:.9g}, total loss {summary['bounded_oracle_reference']['total_loss']:.9g}, and tightness {summary['bounded_oracle_reference']['tightness']:.9g}. It maximizes mean heuristic, whereas this diagnostic minimizes combined regression loss. Differences in MSE or tightness are not by themselves proof of an optimization or constraint error.",'',
        f"Total runtime including file verification and plotting: {summary['runtime_seconds']:.3f} seconds. Optimization/diagnostics wall time summed over ten problems: {summary['optimization_runtime_seconds']:.3f} seconds. Conditions within a problem run together; per-condition timings in the detailed CSV are explicitly amortized, not independently measured timings.",'',
        f"Protected-file verification: {summary['file_verification']['protected_files']} files checked; unchanged={summary['file_verification']['unchanged']}. Manifests before/after and a changed/deleted/added list are saved. Coverage includes original dataset, configs, source/oracles, deployment copies, existing local checkpoints and the local KEV checkout (excluding version-control/virtual-environment/cache directories). No existing pipeline file is written by this script.",'',
        'Artifacts: summary.json, aggregate_results.csv, per_problem_results.csv, per_state_predictions.csv, convergence_curves.csv, per_problem_curves.csv, convergence.png/pdf, diagnostics.png/pdf, and logits/*.npz. NPZ files contain only this standalone experiment\'s best/final logit arrays and ordered trial metadata, not KEV checkpoints.','',
        'Reproduce in a fresh output directory:', '', '```bash',
        '.venv-oracle/bin/python direct_logit_optimization.py --output potential-runs/direct-logit-reproduction',
        '```', '', 'No changes or integration into the existing training pipeline are proposed by this experiment.']
    (output/'diagnostic_report.md').write_text('\n'.join(lines)+'\n')


def run(args):
    repo=Path(__file__).resolve().parent
    output=Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a fresh output directory')
    # Only a dedicated subdirectory of potential-runs is allowed for writes.
    if (repo/'potential-runs').resolve() not in output.parents:
        raise ValueError('Output must be a new dedicated directory inside potential-runs/')
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    before=protected_snapshot(repo,output,args.kev_root)
    (output/'protected_files_before.json').write_text(json.dumps(before,indent=2))
    summary=None
    try:
        problems,checked=load_problems(args.dataset,args.oracle_dir)
        (output/'selection_verification.json').write_text(json.dumps(checked,indent=2))
        (output/'training_problem_ids.json').write_text(json.dumps([p.record['problem_id'] for p in problems],indent=2))
        trials=[Trial(init,seed,lr) for init in args.initializations for seed in args.seeds for lr in args.learning_rates]
        records=[]
        curves=[]
        state_rows=[]
        runtimes=[]
        (output/'logits').mkdir()
        print(json.dumps(dict(phase='preflight',protected_files=len(before),problems=len(problems),
            states=sum(len(p.states) for p in problems),trials_per_problem=len(trials),steps=args.steps,cpu_only=True)),flush=True)
        for p in problems:
            results,history,predictions,arrays,elapsed=fit_problem(p,trials,args.steps,args.curve_every,args.auxiliary_weight)
            records.extend(results)
            curves.extend(history)
            state_rows.extend(predictions)
            runtimes.append(elapsed)
            np.savez_compressed(output/'logits'/f'{p.record["problem_id"]}.npz',
                **arrays,predicates=np.array(p.predicates),trials=np.array([t.name for t in trials]))
            write_csv(output/'per_problem_results.csv',records)
            write_csv(output/'per_problem_curves.csv',curves)
            print(json.dumps(dict(phase='problem',problem_id=p.record['problem_id'],runtime_seconds=elapsed,
                minimum_best_total=min(r['best_total_loss'] for r in results))),flush=True)
        runs=aggregate_records(records,trials)
        curve_rows=aggregate_curves(curves,trials)
        write_csv(output/'aggregate_results.csv',runs)
        write_csv(output/'convergence_curves.csv',curve_rows)
        write_csv(output/'per_state_predictions.csv',state_rows)
        # Reference scalar metrics are read ONLY after all Adam optimization ends.
        oracle_summary=json.loads((Path(args.oracle_dir)/'summary.json').read_text())
        reference=oracle_summary['aggregate']['oracle']
        plot_curves(output,curve_rows,reference)
        summary=dict(complete=True,cpu_only=True,kev_loaded=False,neural_checkpoint_loaded=False,
            oracle_weight_values_loaded=False,oracle_weights_used_as_supervision=False,
            settings=dict(initializations=args.initializations,seeds=args.seeds,learning_rates=args.learning_rates,
                steps=args.steps,curve_every=args.curve_every,auxiliary_weight=args.auxiliary_weight,
                random_distribution='standard normal N(0,1)',logit_dtype='float32',constraint_dtype='float64',
                levels=list(LEVELS),adam_betas=[.9,.999],adam_epsilon=1e-8,threads=args.threads),
            problems=10,evaluated_states=284,non_goal_states=276,goal_states=8,consistency_edges=764,
            independent_problem_trials=len(records),optimizer_updates=len(records)*args.steps,
            runs=runs,bounded_oracle_reference=reference,optimization_runtime_seconds=sum(runtimes),
            runtime_seconds=time.perf_counter()-started,versions=dict(torch=torch.__version__,numpy=np.__version__),
            script_sha256=sha256(__file__),problem_ids=[p.record['problem_id'] for p in problems],
            convergence_criterion='last-250-step sampled loss range <0.1% of starting loss; no early stopping')
    finally:
        after=protected_snapshot(repo,output,args.kev_root)
        verification=verify_snapshot(before,after)
        (output/'protected_files_after.json').write_text(json.dumps(after,indent=2))
        (output/'file_verification.json').write_text(json.dumps(verification,indent=2))
        if not verification['unchanged']:
            raise RuntimeError(f'Protected files changed: {verification}')
    summary['file_verification']=verification
    summary['runtime_seconds']=time.perf_counter()-started
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    report(output,summary)
    print(json.dumps(dict(phase='complete',runtime_seconds=summary['runtime_seconds'],
        independent_problem_trials=len(records),protected_files_unchanged=verification['unchanged'],
        best_run=min(runs,key=lambda r:r['best_total_loss']))),flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',default='potential-runs/direct-logit-optimization')
    ap.add_argument('--dataset',default='blocksworld-repair-v1')
    ap.add_argument('--oracle-dir',default='potential-runs/oracle-overfit')
    ap.add_argument('--kev-root',default='/home/samin/kev',help='Read-only file protection; KEV is never imported')
    ap.add_argument('--steps',type=int,default=2000)
    ap.add_argument('--curve-every',type=int,default=25)
    ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    ap.add_argument('--learning-rates',type=float,nargs='+',default=[.001,.01,.1])
    ap.add_argument('--initializations',choices=['zero','random'],nargs='+',default=['zero','random'])
    ap.add_argument('--auxiliary-weight',type=float,default=.1)
    ap.add_argument('--threads',type=int,default=1)
    args=ap.parse_args()
    if not 1<=args.steps<=2000 or min(args.curve_every,args.threads)<=0 or min(args.learning_rates)<=0:
        ap.error('Require 1..2000 steps, positive intervals, threads and learning rates')
    if args.auxiliary_weight!=.1:
        ap.error('This diagnostic preserves the existing auxiliary weight of 0.1')
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.learning_rates))!=len(args.learning_rates) or len(set(args.initializations))!=len(args.initializations):
        ap.error('Sweep values must be unique')
    run(args)


if __name__=='__main__':
    main()
