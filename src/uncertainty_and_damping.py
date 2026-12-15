"""Cluster uncertainty, error directions and damping diagnostics after freezing."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import protocol as p
from generate_dataset import load_npz,atomic_json
from evaluate_study import scores
ROOT=p.ROOT;E=ROOT/'evaluation'
def macro(cm):
    den=cm.sum(-2)+cm.sum(-1);diag=np.diagonal(cm,axis1=-2,axis2=-1)
    return np.divide(2*diag,den,out=np.zeros_like(diag,dtype=float),where=den>0).mean(-1)
def grouped_confusion(y,pred,groups):
    unique,inverse=np.unique(groups,return_inverse=True);cm=np.bincount(9*inverse+3*y+pred,minlength=len(unique)*9).reshape(len(unique),3,3)
    return unique,cm
def main():
    if not (E/'complete.json').exists():raise RuntimeError('Finish the frozen evaluation first.')
    selected=json.loads((ROOT/'selection_frozen.json').read_text());primary=selected['experiment'];overall=json.loads((ROOT/'overall_selection_frozen.json').read_text())['experiment'] if (ROOT/'overall_selection_frozen.json').exists() else primary;rng=np.random.default_rng(p.SEED+800);rows=[]
    pairs=[('primary_vs_legacy',primary,'legacy_frozen_500'),('new500_vs_legacy','length_500_cnn_transformer','legacy_frozen_500'),('diverse_vs_concentrated','family_diverse','family_concentrated')]
    if overall!=primary:pairs.extend([('overall_vs_legacy',overall,'legacy_frozen_500'),('overall_vs_hybrid_primary',overall,primary)])
    for model in ['cnn_transformer','full']:
        for length in [1500,3000]:pairs.append((f'{model}_{length}_vs_500',f'length_{length}_{model}',f'length_500_{model}'))
    for role in ['id_test','ood_all','ood_balanced_all']:
        for label,a,b in pairs:
            aa=load_npz(E/f'predictions/{a}/{role}_clean.npz');bb=load_npz(E/f'predictions/{b}/{role}_clean.npz')
            if not np.array_equal(aa['sample_id'],bb['sample_id']):raise RuntimeError('Paired comparison identity mismatch.')
            groups,ca=grouped_confusion(aa['y'],aa['probability'].mean(0).argmax(1),aa['physical_group_id']);_,cb=grouped_confusion(bb['y'],bb['probability'].mean(0).argmax(1),aa['physical_group_id'])
            draws=rng.integers(0,len(groups),size=(2000,len(groups)));ma=macro(ca[draws].sum(1));mb=macro(cb[draws].sum(1));difference=ma-mb
            rows.append(dict(role=role,comparison=label,model_a=a,model_b=b,rows=len(aa['y']),parameter_blocks=len(groups),ensemble_f1_a=float(macro(ca.sum(0))),ensemble_f1_b=float(macro(cb.sum(0))),
                difference=float(macro(ca.sum(0))-macro(cb.sum(0))),difference_ci_lower=float(np.quantile(difference,.025)),difference_ci_upper=float(np.quantile(difference,.975)),
                f1_a_ci_lower=float(np.quantile(ma,.025)),f1_a_ci_upper=float(np.quantile(ma,.975)),resamples=2000))
    pd.DataFrame(rows).to_csv(E/'paired_parameter_block_bootstrap.csv',index=False)
    directions=[];damping=[];strata=[]
    for name in dict.fromkeys([primary,overall,'length_500_cnn_transformer','length_1500_cnn_transformer','length_3000_cnn_transformer','legacy_frozen_500']):
        for role in ['id_test','ood_coupling','ood_delta','ood_all','ood_balanced_all']:
            a=load_npz(E/f'predictions/{name}/{role}_clean.npz');y=a['y'];probs=a['probability'];le=a['lyapunov'];delta=a['parameters'][:,0]
            masks={'weak_chaotic':(y==1)&(le[:,0]<.03),'strong_chaotic':(y==1)&(le[:,0]>=.03),'small_LE2_hyper':(y==2)&(le[:,1]<=.02),'larger_LE2_hyper':(y==2)&(le[:,1]>.02)}
            for seed,prob in zip(p.LEARNING['seeds'],probs):
                pred=prob.argmax(1)
                for c in [0,1,2]:
                    mask=y==c
                    for target in range(3):directions.append(dict(experiment=name,role=role,seed=seed,true_class=c,predicted_class=target,support=int(mask.sum()),fraction=float((pred[mask]==target).mean()) if mask.any() else None))
                for label,mask in masks.items():strata.append(dict(experiment=name,role=role,seed=seed,stratum=label,support=int(mask.sum()),correct=int((pred[mask]==y[mask]).sum()),recall=float((pred[mask]==y[mask]).mean()) if mask.any() else None))
                edges=[0.,.008,.017,.036,.076,.16,.3]
                for lo,hi in zip(edges[:-1],edges[1:]):
                    mask=(delta>=lo)&(delta<hi)
                    if mask.any():damping.append(dict(experiment=name,role=role,seed=seed,delta_low=lo,delta_high=hi,**scores(y[mask],prob[mask],le[mask])))
    pd.DataFrame(directions).to_csv(E/'class_error_directions.csv',index=False);pd.DataFrame(strata).to_csv(E/'weak_and_second_exponent_strata.csv',index=False);pd.DataFrame(damping).to_csv(E/'damping_conditional_metrics.csv',index=False)
    if (E/f'predictions/{primary}/delta_stress_clean.npz').exists():
        a=load_npz(E/f'predictions/{primary}/delta_stress_clean.npz');records=json.loads((ROOT/'diagnostics/attempt_records.json').read_text());lookup={r['sample_id']:r for r in records};result=[]
        for i,sample in enumerate(a['sample_id']):
            r=lookup[str(sample)];pred=a['probability'][:,i].argmax(1)
            result.append(dict(sample_id=str(sample),parent_sample_id=r['parent_sample_id'],parent_group=r['physical_group_id'],delta_factor=r['delta_factor'],parent_class=r['parent_class'],verified_class=int(a['y'][i]),
                class_changed=int(r['parent_class']!=a['y'][i]),mean_seed_correct=float((pred==a['y'][i]).mean()),ensemble_prediction=int(a['probability'][:,i].mean(0).argmax())))
        pd.DataFrame(result).to_csv(E/'controlled_damping_responses.csv',index=False)
    attempts=pd.read_csv(ROOT/'dataset/attempt_audit.csv');attempts['accepted']=attempts.status.eq('accepted');attempts['delta_band']=pd.cut(attempts.delta,[0,.008,.017,.036,.076,.16,.3],right=False)
    attempts.groupby(['role','delta_band'],observed=True).agg(attempts=('sample_id','size'),accepted=('accepted','sum'),acceptance_fraction=('accepted','mean')).reset_index().to_csv(E/'numerical_acceptance_by_damping.csv',index=False)
    atomic_json(E/'uncertainty_scope.json',dict(bootstrap_unit='Whole parameter-family block, preserving dependence among simulations within a block.',bootstrap_resamples=2000,
        predictor='Three-seed probability ensemble; seed variability is reported separately.',
        interpretation='Intervals are conditional on these trained models and sampled blocks. Secondary comparisons and overlapping balanced views are exploratory; no universal or multiplicity-adjusted superiority claim follows.',
        damping='Conditional error distributions and same-parent parameter perturbations assess damping sensitivity; they do not prove damping alone caused any model failure.',
        all_test_decisions_remain_frozen=True))
    print('Uncertainty and damping analyses complete.',flush=True)
if __name__=='__main__':main()
