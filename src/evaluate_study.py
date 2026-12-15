"""Frozen Duffing evaluation, paired noise and transparent overlapping views."""
from pathlib import Path
import sys,json,copy,importlib.util
import numpy as np
import pandas as pd
import torch,joblib
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_score,roc_auc_score,confusion_matrix,log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
import protocol as p
import learning as l
import models
import numeric_reference as ref
from generate_dataset import atomic_json,atomic_npz,load_npz,sha
ROOT=p.ROOT;D=ROOT/'prepared';OUT=ROOT/'evaluation'

def freeze_overall_validation_choice():
    """Document an adaptive validation-only secondary choice before any test."""
    plan_path=ROOT/'secondary_selection_plan.json'
    if not plan_path.exists():return None
    plan=json.loads(plan_path.read_text());path=ROOT/'overall_selection_frozen.json'
    if path.exists():
        result=json.loads(path.read_text())
        for relative,digest in zip(result['checkpoint_paths'],result['checkpoint_sha256']):
            if sha(ROOT/relative)!=digest:raise RuntimeError('Frozen overall weights changed.')
        return result
    if (OUT/'predictions').exists() and any((OUT/'predictions').rglob('*.npz')):raise RuntimeError('Cannot add a validation-selected model after heldout prediction begins.')
    summary=pd.read_csv(ROOT/'all_validation_summary.csv');summary=summary[~summary.experiment.str.startswith('family_')]
    best=summary.loc[summary.validation_macro_f1_mean.idxmax()];name=str(best.experiment);cfg=json.loads((ROOT/'fit_registry.json').read_text())[name]
    paths=[f'fits/{name}/seed_{seed}/best.pt' for seed in p.LEARNING['seeds']]
    result=dict(experiment=name,cfg=cfg,length=cfg['length'],seeds=p.LEARNING['seeds'],checkpoint_paths=paths,checkpoint_sha256=[sha(ROOT/q) for q in paths],
        validation_selection=best.to_dict(),dataset_signature=json.loads((D/'complete.json').read_text())['dataset_signature'],
        role='Adaptive secondary overall choice; initially prespecified hybrid primary retained unchanged.',
        plan_sha256=sha(plan_path),selection_basis=plan['rule'],frozen_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),test_predictions_computed=False)
    atomic_json(path,result);print('OVERALL VALIDATION CHOICE FROZEN',name,flush=True);return result

def freeze_evaluation_plan():
    OUT.mkdir(exist_ok=True)
    result=dict(version='fixed_evaluation_v1_before_any_test_predictions',primary_endpoint='Macro-F1 on the complete unique 2048-case unseen Duffing pool.',
        balanced_all='100 per class when available, fixed random sampling within class from the combined OOD pool; overlaps its source pool.',
        balanced_coupling='The earlier prepared coupling-only balanced view, with min(100,minimum coupling-class count) per class, also retained.',
        noise=dict(roles=['id_test','ood_balanced_all'],snr_db=[30,20,10],repetitions=3,features_recomputed=True,
            models='Selected primary, base full and CNN+Transformer, matched recurrent controls, and fixed classical feature baselines; all at the selected length.'),
        uncertainty='Sample SD over 3 trained seeds; separate probability ensemble; exploratory parameter-block bootstrap and paired differences.',
        prediction_policy='No setting is changed in response to ID/OOD/noise results.',
        classical_models=dict(logistic='C=1, balanced classes, max_iter=3000',random_forest='300 trees, min_leaf=2, balanced_subsample',extra_trees='300 trees, min_leaf=2, balanced',hist_gradient='200 iterations, learning_rate=0.08, leaves=31, L2=0.1, training class weights'),
        family_control='Related training subsets are diagnostics; their test scores cannot replace or tune the primary.',
        delta_diagnostic='Related heldout-parent damping perturbations remain separate from independent benchmark metrics.')
    path=OUT/'plan.json'
    if path.exists() and json.loads(path.read_text())!=result:raise RuntimeError('Evaluation plan changed.')
    atomic_json(path,result)
    if (D/'complete.json').exists() and not (OUT/'evaluation_views.npz').exists():
        sp=load_npz(D/'split_indices.npz');y=np.load(D/'y.npy');params=np.load(D/'parameters.npy');all_ix=sp['ood_all'];rng=np.random.default_rng(p.SEED+500)
        n=min(100,int(np.bincount(y[all_ix],minlength=3).min()))
        view={k:sp[k] for k in ['train','validation','id_test','ood_coupling','ood_delta','ood_all']}
        view['ood_balanced_all']=np.concatenate([rng.choice(all_ix[y[all_ix]==c],n,replace=False) for c in range(3)])
        view['ood_coupling_balanced']=sp['ood_balanced'];view['ood_delta_low']=sp['ood_delta'][params[sp['ood_delta'],0]<.008];view['ood_delta_high']=sp['ood_delta'][params[sp['ood_delta'],0]>.16]
        atomic_npz(OUT/'evaluation_views.npz',view);atomic_json(OUT/'evaluation_view_counts.json',{role:dict(rows=len(ix),counts=np.bincount(y[ix],minlength=3).tolist()) for role,ix in view.items()})
    return result

def scores(y,prob,le):
    prob=np.maximum(np.asarray(prob,dtype=np.float64),1e-300);prob/=prob.sum(1,keepdims=True);pred=prob.argmax(1);n=np.bincount(y,minlength=3)
    rec=recall_score(y,pred,labels=[0,1,2],average=None,zero_division=0);pre=precision_score(y,pred,labels=[0,1,2],average=None,zero_division=0)
    result=dict(n=len(y),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),weighted_f1=float(f1_score(y,pred,average='weighted',zero_division=0)),
        balanced_accuracy_present=float(rec[n>0].mean()),macro_f1_present=float(f1_score(y,pred,labels=np.flatnonzero(n),average='macro',zero_division=0)),log_loss=float(log_loss(y,prob,labels=[0,1,2])),
        **{f'support_{c}':int(n[c]) for c in range(3)},**{f'recall_{c}':float(rec[c]) if n[c] else None for c in range(3)},**{f'precision_{c}':float(pre[c]) if n[c] else None for c in range(3)})
    result['macro_auc']=float(roc_auc_score(y,prob,labels=[0,1,2],average='macro',multi_class='ovr')) if np.all(n) else None
    for name,mask,target in [('weak_chaotic',(y==1)&(le[:,0]<.03),1),('strong_chaotic',(y==1)&(le[:,0]>=.03),1),('small_LE2_hyper',(y==2)&(le[:,1]<=.02),2)]:
        result[name+'_n']=int(mask.sum());result[name+'_recall']=float((pred[mask]==target).mean()) if mask.any() else None
    return result

def case(role):
    if role=='delta_stress':return load_npz(ROOT/'diagnostics/delta_stress.npz')
    ix=load_npz(OUT/'evaluation_views.npz')[role]
    return dict(X_long=np.load(D/'observed_3000.npy',mmap_mode='r')[ix],X_features=np.load(D/'features_by_length.npy',mmap_mode='r')[ix],
        y=np.load(D/'y.npy')[ix],sample_id=np.load(D/'sample_id.npy')[ix],physical_group_id=np.load(D/'groups.npy')[ix],lyapunov=np.load(D/'lyapunov.npy')[ix],parameters=np.load(D/'parameters.npy')[ix])
def inputs(data,cfg):
    scale=load_npz(D/f'scalers_{cfg["length"]}.npz');j=[500,1500,3000].index(cfg['length']);x=l.standardize(data['X_long'][:,-cfg['length']:],scale,cfg['normalization']);f=((data['X_features'][:,j]-scale['feature_mean'])/scale['feature_scale']).astype(np.float32)
    return x,f

def fit_classical(length):
    cfg=l.config('mlp',length);d=l.load_data(cfg);train=d.tensors['train'][1].numpy();val=d.tensors['validation'][1].numpy();out={}
    for name in ['logistic','random_forest','extra_trees','hist_gradient']:
        paths=[]
        for seed in p.LEARNING['seeds']:
            folder=ROOT/'classical'/name/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);path=folder/'model.joblib'
            if not (folder/'complete.json').exists():
                if name=='logistic':m=LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=seed)
                elif name=='random_forest':m=RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced_subsample',random_state=seed,n_jobs=1)
                elif name=='extra_trees':m=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced',random_state=seed,n_jobs=1)
                else:m=HistGradientBoostingClassifier(max_iter=200,learning_rate=.08,max_leaf_nodes=31,l2_regularization=.1,random_state=seed)
                if name=='hist_gradient':m.fit(train,d.train_y,sample_weight=d.weights.numpy())
                else:m.fit(train,d.train_y)
                joblib.dump(m,path);prob=m.predict_proba(val);atomic_npz(folder/'validation_predictions.npz',dict(probability=prob,y=d.validation_y,sample_id=d.validation_ids))
                atomic_json(folder/'complete.json',dict(cfg=cfg,seed=seed,model=name,dataset_signature=d.signature,validation=l.metrics(d.validation_y,prob),model_sha256=sha(path),test_scores_used=False))
            info=json.loads((folder/'complete.json').read_text())
            if info['cfg']!=cfg or info['seed']!=seed or info['dataset_signature']!=d.signature or info['model_sha256']!=sha(path):raise RuntimeError('Classical fit cache identity changed.')
            paths.append(path)
        out['feature_'+name]=dict(cfg=cfg,kind='classical',paths=paths)
    return out

def specifications(selected):
    registry=json.loads((ROOT/'fit_registry.json').read_text());spec={name:dict(cfg=cfg,kind='neural',paths=[ROOT/f'fits/{name}/seed_{s}/best.pt' for s in p.LEARNING['seeds']]) for name,cfg in registry.items()}
    spec.update(fit_classical(selected['length']));spec['legacy_frozen_500']=dict(cfg=dict(length=500,normalization='legacy_global',model='cnn_transformer'),kind='legacy',paths=[ROOT/f'legacy_baseline/seed_{s}.pt' for s in p.LEARNING['seeds']])
    return spec
def load_models(description):
    result=[]
    for path in description['paths']:
        if description['kind']=='classical':m=joblib.load(path)
        else:
            cp=torch.load(path,map_location='cpu',weights_only=True)
            if description['kind']=='legacy':
                legacy=ROOT/'legacy_baseline';sys.path.insert(0,str(legacy));import study_engine as old
                if cp['identity']['implementation_sha256']!=sha(old.__file__):raise RuntimeError('Historical model implementation changed.')
                m=old.build_model(cp['identity']['config'])
            else:
                if cp['identity']['model_source_sha256']!=sha(models.__file__) or cp['identity']['training_source_sha256']!=sha(l.__file__):raise RuntimeError('Neural model or training implementation changed.')
                if cp['cfg']!=description['cfg']:raise RuntimeError('Prediction configuration differs from the trained model.')
                if cp['identity']['dataset_signature']!=json.loads((D/'complete.json').read_text())['dataset_signature']:raise RuntimeError('Neural weights belong to another dataset.')
                m=models.build(cp['cfg'])
            m.load_state_dict(cp['model']);m.eval()
        result.append(m)
    return result
def legacy_inputs(data):
    scale=load_npz(ROOT/'legacy_baseline/preprocessing.npz');return (((data['X_long'][:,-500:]-scale['sequence_mean'])/scale['sequence_scale']).astype(np.float32),((data['X_features'][:,0]-scale['feature_mean'])/scale['feature_scale']).astype(np.float32))
def signature(name,description,data,condition):return p.digest(dict(name=name,cfg=description['cfg'],weights=[sha(path) for path in description['paths']],ids=data['sample_id'].tolist(),condition=condition,dataset=json.loads((D/'complete.json').read_text())['dataset_signature']))
def save_prediction(path,probs,data,sig):atomic_npz(path,dict(probability=probs,y=data['y'],sample_id=data['sample_id'],physical_group_id=data['physical_group_id'],lyapunov=data['lyapunov'],parameters=data['parameters'],signature=np.array(sig)))
def prediction(path,description,data,sig,loaded=None,override=None):
    if path.exists():
        a=load_npz(path)
        if str(a['signature'])!=sig:raise RuntimeError('Cached predictions belong to changed data or weights.')
        return a['probability']
    mm=loaded if loaded is not None else load_models(description)
    if override is not None:x,f=override
    elif description['kind']=='legacy':x,f=legacy_inputs(data)
    else:x,f=inputs(data,description['cfg'])
    if description['kind']=='classical':probs=np.stack([m.predict_proba(f) for m in mm])
    else:probs=np.stack([l.predict(m,torch.from_numpy(x),torch.from_numpy(f)) for m in mm])
    if not np.isfinite(probs).all():raise RuntimeError('Nonfinite heldout probabilities.')
    save_prediction(path,probs,data,sig);return probs

def main():
    freeze_evaluation_plan()
    if not (ROOT/'selection_frozen.json').exists():raise RuntimeError('Freeze all validation decisions before heldout evaluation.')
    selected=json.loads((ROOT/'selection_frozen.json').read_text());primary=selected['experiment'];overall=freeze_overall_validation_choice();secondary=overall['experiment'] if overall else primary;l.setup()
    for path,digest in zip(selected['checkpoint_paths'],selected['checkpoint_sha256']):
        if sha(ROOT/path)!=digest:raise RuntimeError('Frozen primary weights changed.')
    start_path=OUT/'heldout_evaluation_start.json';frozen_files=['selection_frozen.json','evaluation/plan.json']+(['overall_selection_frozen.json','secondary_selection_plan.json'] if overall else [])
    if (OUT/'additional_noise_comparison_plan.json').exists():frozen_files.append('evaluation/additional_noise_comparison_plan.json')
    freeze_hashes={name:sha(ROOT/name) for name in frozen_files}
    if start_path.exists():
        if json.loads(start_path.read_text())['freeze_file_sha256']!=freeze_hashes:raise RuntimeError('A model-selection freeze changed after heldout evaluation began.')
    else:
        atomic_json(start_path,dict(started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),freeze_file_sha256=freeze_hashes,existing_test_prediction_files=len(list((OUT/'predictions').rglob('*.npz'))) if (OUT/'predictions').exists() else 0,adaptive_secondary_declared_before_test=bool(overall)))
    spec=specifications(selected);rows=[];confusions=[]
    independent=['id_test','ood_coupling','ood_delta'];derived=['ood_all','ood_balanced_all','ood_coupling_balanced','ood_delta_low','ood_delta_high']
    for name,description in spec.items():
        folder=OUT/'predictions'/name;folder.mkdir(parents=True,exist_ok=True);loaded=None
        roles=['validation']+independent+derived
        if name in [primary,secondary]:roles=['train']+roles
        if name in [primary,secondary,'length_500_cnn_transformer','length_1500_cnn_transformer','length_3000_cnn_transformer','legacy_frozen_500'] and (ROOT/'diagnostics/delta_stress.npz').exists():roles+=['delta_stress']
        for role in roles:
            data=case(role);target=folder/f'{role}_clean.npz';sig=signature(name,description,data,'clean')
            if role in derived and not target.exists():
                source_roles=['ood_coupling'] if role=='ood_coupling_balanced' else ['ood_delta'] if role.startswith('ood_delta_') else ['ood_coupling','ood_delta']
                source=[load_npz(folder/f'{r}_clean.npz') for r in source_roles];ids=np.concatenate([a['sample_id'] for a in source]);values=np.concatenate([a['probability'] for a in source],axis=1);lookup={v:i for i,v in enumerate(ids)};indices=[lookup[v] for v in data['sample_id']];save_prediction(target,values[:,indices],data,sig)
            if not target.exists() and loaded is None:loaded=load_models(description)
            probs=prediction(target,description,data,sig,loaded)
            for seed,prob in zip(p.LEARNING['seeds'],probs):rows.append(dict(experiment=name,role=role,condition='clean',repetition=0,predictor='single_seed',seed=seed,**scores(data['y'],prob,data['lyapunov'])))
            mean=probs.mean(0);rows.append(dict(experiment=name,role=role,condition='clean',repetition=0,predictor='ensemble',seed=-1,**scores(data['y'],mean,data['lyapunov'])))
            confusions.append(dict(experiment=name,role=role,condition='clean',matrix=confusion_matrix(data['y'],mean.argmax(1),labels=[0,1,2]).tolist()))
        print('CLEAN EVALUATED',name,flush=True)
    # Paired noise on one selected observation length; every feature is recomputed.
    base_experiment=json.loads((ROOT/'base_hybrid_selection.json').read_text())['experiment']
    noise_names=[primary,secondary,base_experiment,'refinement_noise',f'length_{selected["length"]}_full',f'length_{selected["length"]}_cnn_transformer']
    if overall and overall['length']!=selected['length']:raise RuntimeError('Secondary noise needs a separately frozen observation-length protocol.')
    policy=[name for name in spec if name.startswith('final_policy_')]
    if policy:noise_names+=policy
    else:
        noise_names += [f'control_{selected["length"]}_cnn_spectral_gru',f'control_{selected["length"]}_cnn_spectral_lstm']
        if selected['cfg']['model']=='cnn_mlp':noise_names += [f'control_{selected["length"]}_gru_mlp',f'control_{selected["length"]}_lstm_mlp']
    noise_names += [n for n in spec if n.startswith('feature_')];noise_names=list(dict.fromkeys(noise_names));loaded_noise={name:load_models(spec[name]) for name in noise_names}
    for role in ['id_test','ood_balanced_all']:
        data=case(role);length=selected['length'];raw=data['X_long'][:,-length:]
        for snr in [30,20,10]:
            for rep in range(3):
                seed=p.SEED+600+snr*100+rep*100003+(0 if role=='id_test' else 10000019);rng=np.random.default_rng(seed);power=np.mean((raw-raw.mean(1,keepdims=True))**2,axis=1,keepdims=True);noise=rng.normal(size=raw.shape)*np.sqrt(power/(10.**(snr/10.)));noisy=(raw+noise).astype(np.float32)
                features=np.stack([ref.extract_features(x.astype(float),.1) for x in noisy]);j=[500,1500,3000].index(length);scale=load_npz(D/f'scalers_{length}.npz');ff=((features-scale['feature_mean'])/scale['feature_scale']).astype(np.float32)
                stats=dict(seed=seed,nominal_snr_db=snr,measured_snr_db_mean=float(np.mean(10*np.log10(np.maximum(power,1e-300)/np.maximum(np.mean(noise**2,axis=1,keepdims=True),1e-300)))))
                atomic_json(OUT/f'noise_stats/{role}_{snr}_rep{rep}.json',stats)
                for name in noise_names:
                    description=spec[name];condition=f'awgn_{snr}_rep{rep}';target=OUT/f'predictions/{name}/{role}_{condition}.npz';sig=signature(name,description,data,condition)
                    xx=l.standardize(noisy,scale,description['cfg']['normalization']);probs=prediction(target,description,data,sig,loaded_noise[name],override=(xx,ff))
                    for seed,prob in zip(p.LEARNING['seeds'],probs):rows.append(dict(experiment=name,role=role,condition=f'awgn_{snr}',repetition=rep,predictor='single_seed',seed=seed,**scores(data['y'],prob,data['lyapunov'])))
                    rows.append(dict(experiment=name,role=role,condition=f'awgn_{snr}',repetition=rep,predictor='ensemble',seed=-1,**scores(data['y'],probs.mean(0),data['lyapunov'])))
                print('NOISE EVALUATED',role,snr,rep,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'all_metrics.csv',index=False);atomic_json(OUT/'confusion_matrices.json',confusions)
    keys=['accuracy','macro_f1','macro_f1_present','weighted_f1','balanced_accuracy_present','macro_auc','recall_0','recall_1','recall_2']
    perseed=frame[frame.predictor.eq('single_seed')].groupby(['experiment','role','condition','seed'],sort=False)[keys].mean().reset_index()
    summary=perseed.groupby(['experiment','role','condition'],sort=False).agg(**{f'{key}_{stat}':(key,stat) for key in keys for stat in ['mean','std']}).reset_index()
    summary.to_csv(OUT/'seed_mean_sd.csv',index=False);frame[frame.predictor.eq('ensemble')].to_csv(OUT/'ensemble_metrics.csv',index=False)
    atomic_json(OUT/'complete.json',dict(primary=primary,overall_validation_choice=secondary,all_test_weights_frozen=True,no_test_based_changes=True,noise_models=noise_names,experiments=list(spec),overlapping_views=derived,independent_core_roles=independent))
    print('FROZEN EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()
