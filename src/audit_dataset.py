"""Independent replay of every accepted numerical decision and feature vector."""
from pathlib import Path
import json
from contextlib import ExitStack
import numpy as np
import pandas as pd
import protocol as p
import numeric_reference as ref
import generate_dataset as g
ROOT=p.ROOT
def main():
    records=json.loads((ROOT/'dataset/attempt_records.json').read_text());good=[r for r in records if r['status']=='accepted'];maxtrace=0.;maxorth=0.;maxfeature=0.;maxpair=0.;replayed=0;endpoints={};verified_les={}
    omega=np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,0.,1.],[0.,0.,-1.,0.]])
    identity_error=0.;rng=np.random.default_rng(p.SEED+400)
    for i in range(30):
        a=good[i];x=rng.uniform(-2,2,4);params=np.array(a['parameters']);J=ref.state_jacobian(x,params);identity_error=max(identity_error,float(np.max(abs(J.T@omega+omega@J+params[0]*omega))))
    if identity_error>1e-12:raise RuntimeError('Uniform damping variational identity failed.')
    # A release compacts checkpoint arrays by block without dropping QR logs.
    # Read either the original run tree or that portable evidence, never infer
    # acceptance from a reported summary alone.
    all_by_block={}
    for record in records:all_by_block.setdefault(record['block_id'],[]).append(record)
    by_block={};evidence_count=0
    for record in good:by_block.setdefault(record['block_id'],[]).append(record)
    for block_id,block_records in by_block.items():
        with ExitStack() as stack:
            compact_path=ROOT/f'dataset/numerical_evidence/{block_id}.npz'
            compact=None;index={}
            first=block_records[0]
            if not (ROOT/f'dataset/blocks/{block_id}/attempts/{first["sample_id"]}/primary.npz').exists():
                compact=stack.enter_context(np.load(compact_path,allow_pickle=False))
                index={(a['sample_id'],a['pass_name']):a for a in json.loads(str(compact['pass_index_json']))}
            expected={(r['sample_id'],'primary') for r in all_by_block[block_id]}
            expected.update((r['sample_id'],'verification') for r in all_by_block[block_id] if 'verification_compute_seconds' in r)
            if compact is not None:
                if not expected.issubset(index):raise RuntimeError('An attempted numerical pass is missing from compact evidence.')
            else:
                for sample,tag in expected:
                    if not (ROOT/f'dataset/blocks/{block_id}/attempts/{sample}/{tag}.npz').exists():raise RuntimeError('An attempted numerical pass checkpoint is missing.')
            evidence_count+=len(expected)
            for record in block_records:
                folder=ROOT/'dataset/blocks'/record['block_id']/'attempts'/record['sample_id'];diags=[]
                if record['plan_hash']!=p.digest(dict(parameters=record['parameters'],initial_state=record['initial_state'])):raise RuntimeError('Parameter/initial-state plan identity changed.')
                for tag in ['primary','verification']:
                    if compact is None:
                        with np.load(folder/f'{tag}.npz',allow_pickle=False) as z:
                            logs=z['block_logs'];meta=json.loads(str(z['meta_json']));q=z['q'];endpoint=z['x']
                    else:
                        entry=index[(record['sample_id'],tag)];prefix=entry['array_prefix'];logs=compact[prefix+'_block_logs'];q=compact[prefix+'_q'];endpoint=compact[prefix+'_x'];meta=entry['checkpoint_meta']
                    expected_identity=p.digest(dict(plan_hash=record['plan_hash'],numerical=p.NUMERICAL,numeric_source=g.NUMERIC_SHA,step=p.NUMERICAL['h' if tag=='primary' else 'verification_h']))
                    if meta['identity']!=expected_identity:raise RuntimeError('Numerical evidence belongs to a different plan, source or step.')
                    d=g.diagnostics(logs,record['parameters'][0])
                    if not g.accepted(d) or d['candidate']!=record['class_id'] or meta['stable']<2:raise RuntimeError('Accepted numerical decision could not be replayed.')
                    diags.append(d);maxtrace=max(maxtrace,d['trace_error']);maxorth=max(maxorth,float(np.max(abs(q.T@q-np.eye(4)))));replayed+=1
                    if tag=='verification':endpoints[record['sample_id']]=endpoint.astype(np.float32);verified_les[record['sample_id']]=d['les']
                difference=abs(diags[0]['les']-diags[1]['les']);limit=.003+.1*np.maximum(abs(diags[0]['les']),abs(diags[1]['les']))+diags[0]['error_band']+diags[1]['error_band']
                if not np.all(difference<=limit):raise RuntimeError('Step-size agreement did not replay.')
                le=diags[1]['les'];delta=record['parameters'][0];maxpair=max(maxpair,float(max(abs(le[0]+le[3]+delta),abs(le[1]+le[2]+delta))))
    lookup={r['sample_id']:r for r in good}
    for block in p.family_blocks():
        a=g.load_npz(ROOT/'dataset/blocks'/block['block_id']/'accepted.npz')
        for j0,(x,features) in enumerate(zip(a['X_long'],a['X_features'])):
            sample=str(a['sample_id'][j0]);record=lookup[sample]
            if int(a['y'][j0])!=record['class_id'] or str(a['role'][j0])!=record['role'] or str(a['physical_group_id'][j0])!=record['physical_group_id']:raise RuntimeError('Observed label or role does not match its numerical record.')
            if not np.array_equal(a['parameters'][j0],record['parameters']) or not np.array_equal(a['initial_state'][j0],record['initial_state']):raise RuntimeError('Observed parameters or IC do not match their numerical record.')
            if not np.array_equal(x[-1],endpoints[sample]) or not np.allclose(a['lyapunov'][j0],verified_les[sample],rtol=0,atol=1e-12):raise RuntimeError('Observed endpoint or spectrum is not linked to its verified numerical pass.')
            for j,length in enumerate([500,1500,3000]):maxfeature=max(maxfeature,float(np.max(abs(ref.extract_features(x[-length:].astype(float),.1)-features[j]))))
    if maxorth>1e-10 or maxfeature>1e-9:raise RuntimeError('Orthonormality/observed-feature replay failed.')
    coverage=pd.read_csv(ROOT/'prepared/coverage_by_class_and_block.csv');g.atomic_json(ROOT/'prepared/numerical_and_feature_audit.json',dict(
        accepted_simulations=len(good),attempts=len(records),independent_pass_decisions_replayed=replayed,all_convergence_sign_trace_step_checks_passed=True,
        total_attempt_pass_checkpoints_preserved=evidence_count,all_attempt_evidence_coverage_passed=True,
        observation_label_parameter_endpoint_linkage_passed=True,
        maximum_spectrum_trace_error=maxtrace,maximum_Q_orthogonality_error=maxorth,maximum_feature_recalculation_error=maxfeature,
        damping_variational_identity_max_error=identity_error,QR_spectrum_pairing_max_deviation_descriptive=maxpair,
        pairing_note='The continuous variational system is conformally symplectic with damping delta. Finite-time QR pair deviations are descriptive, not an added label rule.',
        classifier_inputs='Only observed state windows and observed-window features. Parameters, spectra, IDs, strata and block labels are metadata, not predictors.',
        weak_chaos_retained=True,passed=True))
    print('FULL DATA AUDIT PASSED',len(good),'simulations;',replayed,'independent pass decisions;',maxfeature,'feature error',flush=True)
if __name__=='__main__':main()
