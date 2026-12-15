"""Freeze the new cohort and fit all preprocessing on its training rows only."""
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import protocol as p
from generate_dataset import DATA,load_npz,atomic_json,atomic_npz,sha
OUT=p.ROOT/'prepared'

def main():
    completion=DATA/'complete.json'
    if not completion.exists():raise RuntimeError('Complete all numerical blocks first.')
    OUT.mkdir(exist_ok=True)
    arrays=[];rows=[];signatures={}
    for block in sorted(p.family_blocks(),key=lambda b:b['block_id']):
        folder=DATA/'blocks'/block['block_id'];info=json.loads((folder/'complete.json').read_text());path=folder/'accepted.npz'
        if sha(path)!=info['data_sha256']:raise RuntimeError('Numerical block file changed.')
        a=load_npz(path);start=len(rows);arrays.append(a);signatures[block['block_id']]=info['data_sha256']
        for j in range(len(a['y'])):
            rows.append(dict(row=len(rows),sample_id=str(a['sample_id'][j]),physical_group_id=str(a['physical_group_id'][j]),role=str(a['role'][j]),
                class_id=int(a['y'][j]),block_file=str(path.relative_to(p.ROOT)),block_row=j,
                **dict(zip(p.PARAM_NAMES,a['parameters'][j].tolist())),**{f'LE{k+1}':float(v) for k,v in enumerate(a['lyapunov'][j])}))
    frame=pd.DataFrame(rows);x=np.concatenate([a['X_long'] for a in arrays]);f=np.concatenate([a['X_features'] for a in arrays]);y=frame.class_id.to_numpy(np.int64)
    ids=frame.sample_id.to_numpy(dtype=str);groups=frame.physical_group_id.to_numpy(dtype=str);roles=frame.role.to_numpy(dtype=str)
    if len(x)<12288 or len(np.unique(ids))!=len(ids) or not np.isfinite(x).all() or not np.isfinite(f).all():raise RuntimeError('Dataset count, identity or finite-value check failed.')
    np.save(OUT/'observed_3000.npy',x);np.save(OUT/'features_by_length.npy',f);np.save(OUT/'y.npy',y);np.save(OUT/'sample_id.npy',ids);np.save(OUT/'groups.npy',groups);np.save(OUT/'roles.npy',roles)
    np.save(OUT/'lyapunov.npy',frame[[f'LE{k+1}' for k in range(4)]].to_numpy());np.save(OUT/'parameters.npy',frame[p.PARAM_NAMES].to_numpy())
    split={r:np.flatnonzero(roles==r) for r in ['train','validation','id_test','ood_coupling','ood_delta']};split['ood_all']=np.concatenate([split['ood_coupling'],split['ood_delta']])
    # A fixed random class-conditioned view, independent of all predictions.
    rng=np.random.default_rng(p.SEED+100);n=min(100,int(np.bincount(y[split['ood_coupling']],minlength=3).min()))
    if n:split['ood_balanced']=np.concatenate([rng.choice(split['ood_coupling'][y[split['ood_coupling']]==c],n,replace=False) for c in range(3)])
    else:split['ood_balanced']=np.array([],dtype=np.int64)
    atomic_npz(OUT/'split_indices.npz',split)
    for a in ['train','validation','id_test','ood_coupling','ood_delta']:
        for b in ['train','validation','id_test','ood_coupling','ood_delta']:
            if a>=b:continue
            if set(groups[split[a]])&set(groups[split[b]]):raise RuntimeError('Physical block leakage.')
    hashes={};duplicates=[]
    for i,sequence in enumerate(x):
        digest=hashlib.sha256(sequence.tobytes()).hexdigest()
        if digest in hashes:duplicates.append([hashes[digest],i])
        hashes[digest]=i
    if duplicates:raise RuntimeError('Exactly repeated observed windows were found.')
    tr=split['train'];fit_ids=ids[tr];scalers={}
    for j,length in enumerate([500,1500,3000]):
        window=x[tr,-length:].astype(np.float64);feature=f[tr,j]
        scaler=dict(sequence_mean=window.mean((0,1)),sequence_scale=np.maximum(window.std((0,1)),1e-12),feature_mean=feature.mean(0),feature_scale=np.maximum(feature.std(0),1e-12),fit_sample_id=fit_ids)
        atomic_npz(OUT/f'scalers_{length}.npz',scaler);scalers[length]=dict(fit_rows=len(tr),length=length,fit_role='train')
    params=frame[p.PARAM_NAMES].to_numpy();z=p.transform(params);tree=cKDTree(z[tr]);distances={}
    for role in ['validation','id_test','ood_coupling','ood_delta']:
        distance=tree.query(z[split[role]],p=np.inf)[0];distances[role]=dict(minimum=float(distance.min()),median=float(np.median(distance)))
        if distance.min()<.074999:raise RuntimeError('Declared training/heldout parameter separation failed: '+role)
    coverage=[]
    for role,ix in split.items():
        for c in range(3):
            subset=ix[y[ix]==c];counts=Counter(groups[subset]);coverage.append(dict(role=role,class_id=c,count=len(subset),blocks=len(counts),largest_block_count=max(counts.values()) if counts else 0,largest_block_fraction=max(counts.values())/len(subset) if counts else None,weak_chaotic=int(((y[ix]==1)&(frame.LE1.to_numpy()[ix]<.03)).sum()) if c==1 else 0))
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUT/'coverage_by_class_and_block.csv',index=False)
    for c in range(3):
        a=coverage[coverage.role.eq('train')&coverage.class_id.eq(c)].iloc[0]
        if a['count']==0 or a['blocks']<20 or a['largest_block_fraction']>.2:raise RuntimeError('Class coverage gate failed; investigate before training.')
    # Matched-size/label-count family-concentration experiment uses training only.
    nclass=min(250,int(np.bincount(y[tr],minlength=3).min()));concentrated=[];diverse=[]
    for c in range(3):
        ci=tr[y[tr]==c];by_group={g:np.sort(ci[groups[ci]==g]) for g in np.unique(groups[ci])}
        ordered=sorted(by_group,key=lambda g:(-len(by_group[g]),g));concentrated.extend(np.concatenate([by_group[g] for g in ordered])[:nclass])
        choices=[]
        for depth in range(max(map(len,by_group.values()))):
            for g in sorted(by_group):
                if depth<len(by_group[g]):choices.append(by_group[g][depth])
        diverse.extend(choices[:nclass])
    atomic_npz(OUT/'family_control_indices.npz',dict(concentrated=np.array(concentrated),diverse=np.array(diverse)))
    frame.to_csv(OUT/'manifest.csv',index=False)
    signature=p.digest(dict(blocks=signatures,ids=ids.tolist(),roles=roles.tolist(),labels=y.tolist()))
    result=dict(dataset_signature=signature,accepted_rows=len(x),main_rows=int(np.isin(roles,['train','validation','id_test']).sum()),
        role_counts={r:np.bincount(y[ix],minlength=3).tolist() for r,ix in split.items()},parameter_nearest_training_distances=distances,
        scalers=scalers,all_unique_observation_windows=True,declared_blocks_disjoint=True,balanced_ood_view_overlaps_coupling_pool=True,
        balanced_ood_per_class=n,family_matched_control_per_class=nclass,class_coverage_gate_passed=True,
        old_samples_used=False,models_selected_or_test_predictions_computed=False)
    atomic_json(OUT/'complete.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
