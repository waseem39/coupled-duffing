"""Execute the prespecified validation study; never read test data for selection."""
from pathlib import Path
import json,copy,time,sys,fcntl
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import numpy as np
import pandas as pd
import protocol as p
import learning as l
import numeric_reference as ref
from generate_dataset import atomic_json,atomic_npz,sha,load_npz
ROOT=p.ROOT;FITS=ROOT/'fits'
CONTROLS=['cnn','transformer','mlp','cnn_mlp','transformer_mlp','gru','lstm','gru_mlp','lstm_mlp',
    'cnn_spectral_gru','cnn_spectral_lstm','cnn_spectral_gru_mlp','cnn_spectral_lstm_mlp','raw_time_cnn_transformer','raw_time_full']

def study_plan():
    result=dict(version='fixed_comprehensive_study_v2_before_any_fit',base=p.LEARNING,
        length_study='CNN+spectral Transformer and full CNN+spectral Transformer+MLP at 500/1500/3000, each with all 3 seeds; independent fits.',
        choose_length='Best three-seed validation macro-F1 among the six model/length combinations. All controls then use that length.',
        fixed_controls=CONTROLS,primary_base_eligible=['cnn_mlp','transformer_mlp','cnn_transformer','full'],
        tokenization='All input points enter the raw CNN and full native FFT. Shared five-bin patch projection is adaptively averaged to at most 100 tokens for attention and representation-matched recurrent controls. 500-point spectral models have 50 tokens; 1500/3000 have 100. This keeps trainable capacity fixed and bounds attention cost; stand-alone raw GRU/LSTM retain all five-point tokens.',
        bounded_refinements=['sequence_per_window_normalization','training_noise_30_20_dB','class_block_loss'],
        primary_selection='Best three-seed validation macro-F1 among the four base hybrids and their three declared refinement configurations. Neutral argmax. No test scores read.',
        family_control='At 500 points, fixed CNN+spectral Transformer on concentrated and diverse matched-size, matched-label-count subsets. Not eligible for primary selection.',
        final_policy_recurrent_controls='If a refinement wins, repeat GRU/LSTM controls with its exact loss/noise/normalization policy, preserving the CNN and feature MLP branches of an attention-based primary. For a CNN+MLP primary, compare raw GRU/LSTM+MLP with the same 64-value encoder output and classifier.',
        holdout='All independent ID/OOD predictions wait for final selection_frozen.json, including every follow-up control.',
        old_baseline='Frozen historical 500-point predictor evaluated only after selection, on exactly the new heldout cases. It uses its own saved original scalers.',
        no_rossler=True)
    path=ROOT/'study_plan.json'
    if path.exists() and json.loads(path.read_text())!=result:raise RuntimeError('Study plan changed.')
    atomic_json(path,result);return result

def completed(job):
    name,cfg,seed=job;folder=FITS/name/f'seed_{seed}';path=folder/'complete.json'
    if not path.exists():return None
    result=json.loads(path.read_text())
    identity=dict(cfg=cfg,seed=seed,dataset_signature=json.loads((ROOT/'prepared/complete.json').read_text())['dataset_signature'],
        model_source_sha256=sha(l.models.__file__),training_source_sha256=sha(l.__file__),torch=str(l.torch.__version__),device='cpu')
    if result['run_id']!=p.digest(identity) or result['best_checkpoint_sha256']!=sha(folder/'best.pt'):raise RuntimeError('Completed fit identity or saved weights changed.')
    return dict(experiment=name,**result)
def work(job):
    cached=completed(job)
    if cached is not None:return cached
    name,cfg,seed=job
    # Exactly the same preprocessing and training code; serialize only its
    # temporary high-memory array construction. No values or RNG draws change.
    original=l.load_data
    def serialized_load(config):
        lock=ROOT/'runtime_checks/locks/data_loading.lock';lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a+') as handle:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
            return original(config)
    l.load_data=serialized_load
    try:return dict(experiment=name,**l.train(cfg,seed,FITS/name/f'seed_{seed}'))
    finally:l.load_data=original
def run_jobs(jobs,workers):
    rows=[];pending=[]
    for job in jobs:
        cached=completed(job)
        if cached is None:pending.append(job)
        else:rows.append(cached);print('REUSE COMPLETE',cached['experiment'],cached['seed'],flush=True)
    if not pending:return rows
    # Fresh worker per fit prevents retained allocator high-water memory from
    # accumulating across unrelated sequence lengths and model families.
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),max_tasks_per_child=1) as pool:
        for f in as_completed([pool.submit(work,j) for j in pending]):
            row=f.result();rows.append(row);print('FIT COMPLETE',row['experiment'],row['seed'],row['validation_macro_f1'],flush=True)
    return rows
def fit_summary(names):
    rows=[]
    for name in names:
        for seed in p.LEARNING['seeds']:
            a=json.loads((FITS/name/f'seed_{seed}/complete.json').read_text());rows.append(dict(experiment=name,**a))
    frame=pd.DataFrame(rows);summary=frame.groupby('experiment',sort=False).agg(validation_macro_f1_mean=('validation_macro_f1','mean'),validation_macro_f1_sd=('validation_macro_f1','std'),validation_accuracy_mean=('validation_accuracy','mean'),train_accuracy_mean=('train_accuracy','mean'),train_macro_f1_mean=('train_macro_f1','mean')).reset_index()
    return frame,summary

def prepare_noise(length):
    folder=ROOT/'prepared'/f'noise_training_{length}';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return
    raw=np.load(ROOT/'prepared/observed_3000.npy',mmap_mode='r');tr=load_npz(ROOT/'prepared/split_indices.npz')['train'];source=raw[tr,-length:];rng=np.random.default_rng(p.SEED+200+length)
    for snr in [30,20]:
        mean=source.mean(1,keepdims=True);power=np.mean((source-mean)**2,axis=1,keepdims=True)
        noisy=(source+rng.normal(size=source.shape)*np.sqrt(power/(10.**(snr/10.)))).astype(np.float32)
        features=np.stack([ref.extract_features(x.astype(float),.1) for x in noisy]);np.save(folder/f'sequence_{snr}.npy',noisy);np.save(folder/f'features_{snr}.npy',features)
    atomic_json(folder/'complete.json',dict(length=length,rows=len(tr),role='training_only',snrs=[30,20],features_recomputed=True,sample_order='frozen training indices'))

def main(workers=3):
    plan=study_plan()
    if not (ROOT/'prepared/complete.json').exists():raise RuntimeError('Finish numerical generation and preparation first.')
    if not json.loads((ROOT/'prepared/complete.json').read_text())['class_coverage_gate_passed']:raise RuntimeError('Class coverage gate failed.')
    if (ROOT/'selection_frozen.json').exists():
        selected=json.loads((ROOT/'selection_frozen.json').read_text())
        if selected['dataset_signature']!=json.loads((ROOT/'prepared/complete.json').read_text())['dataset_signature']:raise RuntimeError('Frozen study data identity changed.')
        for relative,digest in zip(selected['checkpoint_paths'],selected['checkpoint_sha256']):
            if sha(ROOT/relative)!=digest:raise RuntimeError('Frozen selected weights changed.')
        registry=json.loads((ROOT/'fit_registry.json').read_text())
        for name,cfg in registry.items():
            for seed in p.LEARNING['seeds']:
                if completed((name,cfg,seed)) is None:raise RuntimeError('Frozen study has a missing completed fit.')
        print('REUSING COMPLETE VALIDATION-FROZEN STUDY; selection timestamp and weights retained.',flush=True);return
    registry={};jobs=[]
    for length in [500,1500,3000]:
        for model in ['cnn_transformer','full']:
            name=f'length_{length}_{model}';cfg=l.config(model,length);registry[name]=cfg
            jobs.extend((name,cfg,seed) for seed in p.LEARNING['seeds'])
    atomic_json(ROOT/'fit_registry.json',registry);run_jobs(jobs,workers)
    frame,summary=fit_summary(list(registry));summary.to_csv(ROOT/'length_validation_summary.csv',index=False)
    best=summary.loc[summary.validation_macro_f1_mean.idxmax()];initial_name=best.experiment;length=registry[initial_name]['length']
    atomic_json(ROOT/'length_selection.json',dict(selected_initial_model=initial_name,length=length,criterion='Three-seed mean validation macro-F1',table=summary.to_dict('records'),test_feedback_used=False))
    jobs=[]
    for model in CONTROLS:
        name=f'control_{length}_{model}';cfg=l.config(model,length);registry[name]=cfg;jobs.extend((name,cfg,seed) for seed in p.LEARNING['seeds'])
    for subset in ['concentrated','diverse']:
        name='family_'+subset;cfg=l.config('cnn_transformer',500,subset=subset);registry[name]=cfg;jobs.extend((name,cfg,seed) for seed in p.LEARNING['seeds'])
    atomic_json(ROOT/'fit_registry.json',registry);run_jobs(jobs,workers)
    eligible=[f'length_{length}_{model}' for model in ['cnn_transformer','full']]+[f'control_{length}_{model}' for model in ['cnn_mlp','transformer_mlp']]
    _,summary=fit_summary(eligible);base_name=summary.loc[summary.validation_macro_f1_mean.idxmax(),'experiment'];base=registry[base_name]
    atomic_json(ROOT/'base_hybrid_selection.json',dict(experiment=base_name,cfg=base,validation_table=summary.to_dict('records'),no_test_feedback=True))
    prepare_noise(length);jobs=[]
    for label,changes in [('per_window',dict(normalization='per_window')),('noise',dict(noise_training=True)),('class_block',dict(class_block_weighted=True))]:
        name='refinement_'+label;cfg=copy.deepcopy(base);cfg.update(changes);registry[name]=cfg;eligible.append(name);jobs.extend((name,cfg,seed) for seed in p.LEARNING['seeds'])
    atomic_json(ROOT/'fit_registry.json',registry);run_jobs(jobs,workers)
    _,summary=fit_summary(eligible);summary.to_csv(ROOT/'primary_validation_selection.csv',index=False)
    selected_name=summary.loc[summary.validation_macro_f1_mean.idxmax(),'experiment'];selected_cfg=registry[selected_name]
    # Repeat representation-matched recurrent controls under a winning changed policy.
    if selected_name.startswith('refinement_'):
        jobs=[]
        for cell in ['gru','lstm']:
            if selected_cfg['model'] in ['cnn_transformer','full']:model='cnn_spectral_'+cell+('_mlp' if selected_cfg['model']=='full' else '')
            elif selected_cfg['model']=='transformer_mlp':model='spectral_'+cell+'_mlp'
            else:model=cell+'_mlp'
            name='final_policy_'+model
            cfg=copy.deepcopy(selected_cfg);cfg['model']=model;registry[name]=cfg;jobs.extend((name,cfg,seed) for seed in p.LEARNING['seeds'])
        atomic_json(ROOT/'fit_registry.json',registry);run_jobs(jobs,workers)
    frame,summary=fit_summary(list(registry));frame.drop(columns=['cfg']).to_csv(ROOT/'all_training_runs.csv',index=False);summary.to_csv(ROOT/'all_validation_summary.csv',index=False)
    paths=[str((FITS/selected_name/f'seed_{seed}/best.pt').relative_to(ROOT)) for seed in p.LEARNING['seeds']]
    frozen=dict(experiment=selected_name,cfg=selected_cfg,length=length,seeds=p.LEARNING['seeds'],checkpoint_paths=paths,checkpoint_sha256=[sha(ROOT/q) for q in paths],
        dataset_signature=json.loads((ROOT/'prepared/complete.json').read_text())['dataset_signature'],
        validation_selection=summary[summary.experiment.eq(selected_name)].iloc[0].to_dict(),
        frozen_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),test_predictions_computed=False,
        selection_basis='Only validation data, from a fixed family-block split. No independent ID, OOD or noise-test score used.')
    atomic_json(ROOT/'selection_frozen.json',frozen);print('PRIMARY FROZEN',json.dumps(frozen),flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 3)
