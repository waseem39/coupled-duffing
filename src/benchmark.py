"""Single-core CPU latency and explicitly privileged known-equation comparators."""
from pathlib import Path
import os,json,time,platform,tempfile,importlib.metadata
import numpy as np
import pandas as pd
import torch
import protocol as p
import learning as l
import numerics as num
import numeric_reference as ref
import evaluate_study as ev
from generate_dataset import atomic_json,load_npz,run_pass
ROOT=p.ROOT;OUT=ROOT/'evaluation/latency'

def plan():
    result=dict(version='latency_and_known_equations_v1',cpu_threads=1,
        latency='First heldout ID case, fixed seed 42 weights. Ten warmups; 100 single-case and 20 batch-64 repetitions. Median and 95th percentile wall time. No observation acquisition, file I/O or JIT compilation in neural timing.',
        conventional='First six accepted sample IDs per true class in the independent ID set, selected without predictions. Known parameters, initial states and exact forcing phase are supplied only to the conventional integrator.',
        short_spectrum='Restart tangent basis at identity from the first observed float32 state; RK4 h=.005 with QR=.1 over the exact (L-1)*.1 duration. Classify estimated finite-window exponents at .002 WITHOUT claiming converged ground truth.',
        full_spectrum='Rerun the complete primary and fine verification from original initial states, with the same rejection/acceptance gates. Timings include their numerical checkpoint I/O but exclude compilation. Separate from the short-spectrum estimate.',
        scope='CPU wall-clock comparison conditional on this hardware; no hard real-time guarantee, no parameter-free equivalence, no claims about physical seconds per model time unit.')
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'plan.json'
    if path.exists() and json.loads(path.read_text())!=result:raise RuntimeError('Latency plan changed.')
    atomic_json(path,result);return result

def timed(function,repeats):
    for _ in range(10):function()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter();function();values.append(1000*(time.perf_counter()-start))
    return dict(median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),repetitions=repeats)

def main():
    plan()
    if not (ROOT/'selection_frozen.json').exists():raise RuntimeError('Freeze validation selection first.')
    # A single fixed core and one Torch/BLAS thread make the timing scope explicit.
    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else []
    if affinity:os.sched_setaffinity(0,{affinity[0]})
    l.setup();selected=json.loads((ROOT/'selection_frozen.json').read_text());length=selected['length'];data=ev.case('id_test')
    specs=ev.specifications(selected)
    overall=json.loads((ROOT/'overall_selection_frozen.json').read_text())['experiment'] if (ROOT/'overall_selection_frozen.json').exists() else selected['experiment']
    names=[selected['experiment'],overall,f'length_{length}_full',f'length_{length}_cnn_transformer',f'control_{length}_gru',f'control_{length}_lstm']
    names += [n for n in specs if n.startswith('final_policy_') or n.startswith('feature_')]
    names=list(dict.fromkeys(names));rows=[]
    for name in names:
        description=specs[name];net=ev.load_models(description)[0];cfg=description['cfg'];scale=load_npz(ROOT/f'prepared/scalers_{cfg["length"]}.npz');raw=data['X_long'][:64,-cfg['length']:];x,f=ev.inputs({k:v[:64] for k,v in data.items()},cfg)
        for batch,reps in [(1,100),(64,20)]:
            xx=torch.from_numpy(x[:batch]);ff=torch.from_numpy(f[:batch])
            if description['kind']=='classical':predict=lambda:net.predict_proba(f[:batch])
            else:
                @torch.inference_mode()
                def predict():return net(xx,ff).softmax(1)
            rows.append(dict(experiment=name,stage='model_only',batch_size=batch,**timed(predict,reps)))
        # Every requested branch receives exactly the same observed window.
        @torch.inference_mode()
        def end_to_end(common_features=True):
            observed=raw[:1]
            needed=description['kind']=='classical' or 'mlp' in getattr(net,'active',())
            if common_features or needed:
                feat=ref.extract_features(observed[0].astype(float),.1)[None];ff=((feat-scale['feature_mean'])/scale['feature_scale']).astype(np.float32)
            else:ff=np.zeros((1,18),dtype=np.float32)
            if description['kind']=='classical':return net.predict_proba(ff)
            xx=l.standardize(observed,scale,cfg['normalization']);return net(torch.from_numpy(xx),torch.from_numpy(ff)).softmax(1)
        rows.append(dict(experiment=name,stage='shared_observed_preprocess_and_model',batch_size=1,**timed(end_to_end,100)))
        rows.append(dict(experiment=name,stage='required_observed_preprocess_and_model',batch_size=1,**timed(lambda:end_to_end(False),100)))
        print('TIMED',name,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'cpu_latency.csv',index=False)
    records=json.loads((ROOT/'dataset/attempt_records.json').read_text());chosen=[]
    for c in range(3):chosen.extend(sorted([r for r in records if r['role']=='id_test' and r['status']=='accepted' and r['class_id']==c],key=lambda r:r['sample_id'])[:6])
    ids={str(sample):i for i,sample in enumerate(data['sample_id'])};short=[];full=[]
    # Compile both interval variants before starting numerical timing.
    num.advance(np.array([.1,0.,.2,0.]),np.eye(4),np.array([.05,1.,1.,-.5,1.,.5,1.5,1.]),0.,.005,1.,.1)
    with tempfile.TemporaryDirectory(prefix='duffing_known_equations_') as directory:
        for record in chosen:
            i=ids[record['sample_id']];params=np.array(record['parameters']);tail=data['X_long'][i]
            for length0 in [500,1500,3000]:
                span=(length0-1)*.1;t0=record['observed_end_time']-span;started=time.perf_counter()
                x,q,logs,obs,code=num.advance(tail[-length0].astype(float),np.eye(4),params,t0,.005,span,.1)
                ms=1000*(time.perf_counter()-started);les=np.sort(logs/span)[::-1];pred=2 if les[1]>.002 else 1 if les[0]>.002 else 0
                short.append(dict(sample_id=record['sample_id'],physical_group_id=record['physical_group_id'],true_class=record['class_id'],length=length0,span_model_units=span,predicted_class=pred,code=code,latency_ms=ms,**{f'LE{j+1}':v for j,v in enumerate(les)}))
            folder=Path(directory)/record['sample_id'];folder.mkdir();started=time.perf_counter()
            first=run_pass(record,folder,'primary',p.NUMERICAL['h']);fine=run_pass(record,folder,'verification',p.NUMERICAL['verification_h']);seconds=time.perf_counter()-started
            d1,d2=first['diagnostics'],fine['diagnostics'];difference=abs(d1['les']-d2['les']);limit=.003+.1*np.maximum(abs(d1['les']),abs(d2['les']))+d1['error_band']+d2['error_band']
            agreement=first['outcome']=='accepted' and fine['outcome']=='accepted' and first['diagnostics']['candidate']==fine['diagnostics']['candidate']==record['class_id'] and bool(np.all(difference<=limit))
            full.append(dict(sample_id=record['sample_id'],true_class=record['class_id'],total_seconds=seconds,primary_seconds=first['seconds'],verification_seconds=fine['seconds'],primary_le_time=first['diagnostics']['le_time'],verification_le_time=fine['diagnostics']['le_time'],label_reproduced=agreement))
    sf=pd.DataFrame(short);sf.to_csv(OUT/'known_equation_short_spectrum.csv',index=False);pd.DataFrame(full).to_csv(OUT/'known_equation_full_spectrum.csv',index=False)
    summary=[]
    for length0,frame in sf.groupby('length'):
        prob=np.eye(3)[frame.predicted_class];scores=ev.scores(frame.true_class.to_numpy(),prob,np.zeros((len(frame),4)))
        summary.append(dict(length=int(length0),known_parameter_comparator=True,rows=len(frame),accuracy=scores['accuracy'],macro_f1=scores['macro_f1'],median_ms=float(frame.latency_ms.median()),p95_ms=float(frame.latency_ms.quantile(.95))))
    pd.DataFrame(summary).to_csv(OUT/'known_equation_short_summary.csv',index=False)
    package_names=['torch','numpy','scipy','scikit-learn','pandas','numba','joblib','matplotlib','nbformat','ipython']
    env=dict(platform=platform.platform(),python=platform.python_version(),cpu_description=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown'),
        visible_cpu_count=os.cpu_count(),allowed_cpu_affinity_before_pin=affinity,benchmarked_cpu=affinity[0] if affinity else None,torch_threads=torch.get_num_threads(),cuda_available=torch.cuda.is_available(),versions={n:importlib.metadata.version(n) for n in package_names})
    atomic_json(OUT/'environment.json',env);atomic_json(OUT/'complete.json',dict(selected_experiment=selected['experiment'],primary_length=length,observation_span_model_units=(length-1)*.1,full_reference_rows=len(full),all_full_labels_reproduced=all(r['label_reproduced'] for r in full),full_reference_median_seconds=float(np.median([r['total_seconds'] for r in full])),scope=plan()['scope']))
    print('LATENCY AND KNOWN-EQUATION COMPARATORS COMPLETE',flush=True)
if __name__=='__main__':main()
