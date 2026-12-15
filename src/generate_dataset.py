"""Resumable global-family Duffing generation with compact numerical evidence."""
from pathlib import Path
import os,sys,json,time,hashlib,copy
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from collections import Counter
import protocol as p
import numerics as num
import numeric_reference as ref
ROOT=p.ROOT;DATA=ROOT/'dataset';NUMERIC_SHA=hashlib.sha256(Path(num.__file__).read_bytes()).hexdigest()

def safe(x):
    if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe(v) for v in x]
    if isinstance(x,np.ndarray):return safe(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.bool_,)):return bool(x)
    return x
def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False));os.replace(tmp,path)
def atomic_npz(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    os.replace(tmp,path)
def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def sensitivity(diag):
    answers=[]
    for factor in p.NUMERICAL['threshold_sensitivity_factors']:
        eps=p.NUMERICAL['positive_tol']*factor;lower=np.asarray(diag['lower']);upper=np.asarray(diag['upper'])
        answers.append(0 if upper[0]<eps else 1 if lower[0]>eps and upper[1]<eps else 2 if lower[1]>eps else -1)
    return answers
def diagnostics(logs,delta):
    d=ref.spectrum_diagnostics(np.asarray(logs),p.NUMERICAL['block_time'],delta,p.NUMERICAL)
    d['threshold_classes']=sensitivity(d);return d
def accepted(diag):return bool(diag['converged'] and diag['trace_ok'] and diag['candidate']>=0 and len(set(diag['threshold_classes']))==1 and diag['threshold_classes'][0]==diag['candidate'])

def run_pass(plan,folder,tag,h):
    path=folder/f'{tag}.npz';identity=p.digest(dict(plan_hash=plan['plan_hash'],numerical=p.NUMERICAL,numeric_source=NUMERIC_SHA,step=h))
    elapsed=0.;tail=np.empty((0,4));logs=[];stable=0;last=-2;outcome='running';started=time.perf_counter();seconds=0.
    if path.exists():
        a=load_npz(path);meta=json.loads(str(a['meta_json']))
        if meta['identity']!=identity:raise RuntimeError('Numerical checkpoint identity changed: '+str(path))
        x=a['x'];q=a['q'];logs=list(a['block_logs']);tail=a['tail'];elapsed=meta['elapsed'];stable=meta['stable'];last=meta['last_candidate'];outcome=meta['outcome'];seconds=meta['compute_seconds']
        if outcome!='running':return dict(outcome=outcome,diagnostics=diagnostics(logs,plan['parameters'][0]) if logs else None,tail=tail,seconds=seconds)
    else:
        x=np.array(plan['initial_state'],dtype=float);q=np.eye(4)
        x,q,ll,discard,code=num.advance(x,q,np.array(plan['parameters']),0.,h,p.NUMERICAL['transient_time'])
        if code:return dict(outcome='unbounded_or_singular_transient',diagnostics=None,tail=tail,seconds=time.perf_counter()-started)
    def save(outcome):
        atomic_npz(path,dict(x=x,q=q,block_logs=np.array(logs),tail=tail,meta_json=np.array(json.dumps(dict(identity=identity,elapsed=elapsed,stable=stable,last_candidate=last,outcome=outcome,compute_seconds=seconds+time.perf_counter()-started)))))
    maximum=p.NUMERICAL['max_le_time'];block=p.NUMERICAL['block_time'];params=np.array(plan['parameters'])
    while elapsed<maximum:
        t=p.NUMERICAL['transient_time']+elapsed
        x,q,ll,obs,code=num.advance(x,q,params,t,h,block)
        if code:outcome='unbounded_or_singular';break
        elapsed+=block;logs.append(ll);tail=np.concatenate([tail,obs],axis=0)[-3000:]
        if round(elapsed)%round(p.NUMERICAL['decision_interval'])==0:
            diag=diagnostics(logs,params[0]);candidate=diag['candidate'];good=accepted(diag)
            stable=stable+1 if good and candidate==last else (1 if good else 0);last=candidate
            if stable>=p.NUMERICAL['consecutive_checks']:outcome='accepted';break
        if round(elapsed)%round(p.NUMERICAL['checkpoint_interval'])==0:save('running')
    if outcome=='running':
        diag=diagnostics(logs,params[0]);outcome='not_converged' if not diag['converged'] else 'ambiguous_or_insufficient_stability'
    save(outcome)
    return dict(outcome=outcome,diagnostics=diagnostics(logs,params[0]) if logs else None,tail=tail,seconds=seconds+time.perf_counter()-started)

def attempt(plan,root=None):
    root=DATA if root is None else Path(root);folder=root/'blocks'/plan['block_id']/'attempts'/plan['sample_id'];folder.mkdir(parents=True,exist_ok=True);result=folder/'record.json'
    if result.exists():return json.loads(result.read_text())
    atomic_json(folder/'plan.json',plan);started=time.perf_counter();primary=run_pass(plan,folder,'primary',p.NUMERICAL['h'])
    record=dict(**plan,status=primary['outcome'],class_id=-1,primary_diagnostics=primary['diagnostics'],primary_compute_seconds=primary['seconds'])
    if primary['outcome']=='accepted':
        fine=run_pass(plan,folder,'verification',p.NUMERICAL['verification_h']);record.update(status='verification_'+fine['outcome'],verification_diagnostics=fine['diagnostics'],verification_compute_seconds=fine['seconds'])
        if fine['outcome']=='accepted':
            a,b=primary['diagnostics'],fine['diagnostics'];difference=abs(np.array(a['les'])-np.array(b['les']))
            limit=p.NUMERICAL['verification_atol']+p.NUMERICAL['verification_rtol']*np.maximum(abs(np.array(a['les'])),abs(np.array(b['les'])))+np.array(a['error_band'])+np.array(b['error_band'])
            record.update(step_difference=difference,step_difference_limit=limit)
            if a['candidate']==b['candidate'] and np.all(difference<=limit):
                observed=fine['tail'].astype(np.float32)
                if observed.shape!=(3000,4):raise RuntimeError('Insufficient observed history.')
                feats=np.stack([ref.extract_features(observed[-length:].astype(np.float64),.1) for length in [500,1500,3000]])
                atomic_npz(folder/'sample.npz',dict(X_long=observed,X_features=feats,y=np.array(b['candidate'],dtype=np.int64),lyapunov=np.array(b['les']),parameters=np.array(plan['parameters']),initial_state=np.array(plan['initial_state'])))
                record.update(status='accepted',class_id=int(b['candidate']),sample_sha256=sha(folder/'sample.npz'),
                    observed_end_time=p.NUMERICAL['transient_time']+b['le_time'],maximum_float32_quantization_error=float(np.max(abs(fine['tail']-observed))))
            else:record['status']='verification_disagreement'
    record['total_elapsed_seconds']=time.perf_counter()-started;atomic_json(result,record);return safe(record)

def block_work(block):
    directory=DATA/'blocks'/block['block_id'];directory.mkdir(parents=True,exist_ok=True);done=directory/'complete.json'
    if done.exists():
        info=json.loads(done.read_text())
        if info['block']!=block or sha(directory/'accepted.npz')!=info['data_sha256']:raise RuntimeError('Block completion mismatch.')
        return info
    records=[];good=[];began=time.perf_counter()
    for plan in p.block_plans(block):
        r=attempt(plan);records.append(r)
        if r['status']=='accepted':good.append(r)
        atomic_json(directory/'progress.json',dict(block=block['block_id'],role=block['role'],attempts=len(records),accepted=len(good),target=block['target_accepted'],class_counts=np.bincount([r['class_id'] for r in good],minlength=3),seconds=time.perf_counter()-began))
        if len(good)>=block['target_accepted']:break
    atomic_json(directory/'attempt_records.json',records)
    if len(good)<block['target_accepted']:raise RuntimeError('Numerical acceptance quota not reached for '+block['block_id']+'; preserve all outcomes and investigate.')
    samples=[load_npz(directory/'attempts'/r['sample_id']/'sample.npz') for r in good]
    arrays={key:np.stack([s[key] for s in samples]) for key in ['X_long','X_features','y','lyapunov','parameters','initial_state']}
    arrays.update(sample_id=np.array([r['sample_id'] for r in good]),physical_group_id=np.array([block['block_id']]*len(good)),role=np.array([block['role']]*len(good)))
    atomic_npz(directory/'accepted.npz',arrays)
    info=dict(block=block,attempts=len(records),accepted=len(good),class_counts=np.bincount(arrays['y'],minlength=3),status_counts=pd.Series([r['status'] for r in records]).value_counts().to_dict(),data_sha256=sha(directory/'accepted.npz'),seconds=time.perf_counter()-began)
    atomic_json(done,info);return safe(info)

def collect():
    blocks=p.family_blocks();infos=[];records=[]
    for block in blocks:
        folder=DATA/'blocks'/block['block_id'];done=folder/'complete.json'
        if done.exists():infos.append(json.loads(done.read_text()))
    accepted_counts={r:np.sum([i['class_counts'] for i in infos if i['block']['role']==r],axis=0).tolist() if any(i['block']['role']==r for i in infos) else [0,0,0] for r in ['train','validation','id_test','ood_coupling','ood_delta']}
    summary=dict(completed_blocks=len(infos),total_blocks=len(blocks),accepted=sum(i['accepted'] for i in infos),attempts=sum(i['attempts'] for i in infos),accepted_counts=accepted_counts,
        statuses=dict(sum((Counter(i['status_counts']) for i in infos),Counter())))
    atomic_json(DATA/'progress.json',summary)
    if len(infos)==len(blocks):
        for b in blocks:records.extend(json.loads((DATA/'blocks'/b['block_id']/'attempt_records.json').read_text()))
        if summary['accepted']<12288:raise RuntimeError('Dataset target not achieved.')
        allclasses=np.sum(list(accepted_counts.values()),axis=0)
        if np.any(allclasses==0):raise RuntimeError('A physical regime is absent; never force a label.')
        atomic_json(DATA/'attempt_records.json',records);atomic_json(DATA/'complete.json',dict(**summary,numerical_source_sha256=NUMERIC_SHA,all_three_classes_present=True,previous_trajectories_used=False))
        frame=[]
        for r in records:
            row={k:r[k] for k in ['sample_id','block_id','physical_group_id','role','domain','attempt_number','status','class_id']};row.update(dict(zip(p.PARAM_NAMES,r['parameters'])))
            if r['status']=='accepted':row.update({f'LE{j+1}':x for j,x in enumerate(r['verification_diagnostics']['les'])})
            frame.append(row)
        pd.DataFrame(frame).to_csv(DATA/'attempt_audit.csv',index=False)
    return summary

def main(workers=7):
    p.freeze_protocol();DATA.mkdir(exist_ok=True)
    gate=ROOT/'validation/numerical_gate.json'
    if not gate.exists() or not json.loads(gate.read_text())['passed']:raise RuntimeError('Pass independent numerical validation before the large run.')
    if json.loads(gate.read_text())['numerical_source_sha256']!=NUMERIC_SHA:raise RuntimeError('Numerical implementation changed after validation.')
    if (DATA/'complete.json').exists():
        for block in p.family_blocks():
            folder=DATA/'blocks'/block['block_id'];info=json.loads((folder/'complete.json').read_text())
            if sha(folder/'accepted.npz')!=info['data_sha256']:raise RuntimeError('A completed numerical block is damaged.')
        print('REUSING COMPLETE VERIFIED DATASET',json.dumps(json.loads((DATA/'complete.json').read_text())),flush=True);return
    num.advance(np.array([.1,0.,.2,0.]),np.eye(4),np.array([.05,1.,1.,-.5,1.,.5,1.5,1.]),0.,.01,1.)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('fork')) as pool:
        jobs=[pool.submit(block_work,b) for b in p.family_blocks()]
        for future in as_completed(jobs):
            info=future.result();summary=collect()
            print('BLOCK',info['block']['block_id'],'accepted',summary['accepted'],'/',12288,'classes',summary['accepted_counts'],flush=True)
    print('DATASET COMPLETE',json.dumps(collect()),flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 7)
