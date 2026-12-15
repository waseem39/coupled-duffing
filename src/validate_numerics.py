"""Independent checks required before the 12,288-case production dataset."""
from pathlib import Path
import sys,time,json,hashlib
import numpy as np
from scipy.integrate import solve_ivp
import numerics as n
import numeric_reference as r
import protocol as p
import generate_dataset as g

def main():
    folder=p.ROOT/'validation';folder.mkdir(exist_ok=True);rng=np.random.default_rng(2026111202);tests=[]
    params=np.array([.035,1.1,1.2,-.4,1.4,.65,2.4,1.2]);x=np.array([.1,-.2,.3,.05]);z=np.r_[x,np.eye(4).ravel()]
    jacerr=0.
    for i in range(30):
        xx=rng.uniform(-2,2,4);eps=1e-6;fd=np.column_stack([(r.state_rhs(.17,xx+eps*np.eye(4)[j],params)-r.state_rhs(.17,xx-eps*np.eye(4)[j],params))/(2*eps) for j in range(4)])
        jacerr=max(jacerr,float(np.max(abs(fd-r.state_jacobian(xx,params)))))
    tests.append(dict(check='analytic_Jacobian_vs_finite_difference',error=jacerr,tolerance=1e-7,passed=jacerr<1e-7))
    qrerr=0.;ortherr=0.
    for i in range(100):
        a=rng.normal(size=(4,4));zz=np.r_[np.zeros(4),a.ravel()];logs=np.zeros(4);code=n.qr_reorthogonalize(zz,logs);q=zz[4:].reshape(4,4);qq,rr=np.linalg.qr(a)
        qrerr=max(qrerr,float(np.max(abs(logs-np.log(abs(np.diag(rr)))))));ortherr=max(ortherr,float(np.max(abs(q.T@q-np.eye(4)))))
        if code:raise RuntimeError('Reorthogonalized QR failed.')
    tests.append(dict(check='QR_logs_vs_LAPACK',error=qrerr,tolerance=1e-10,passed=qrerr<1e-10));tests.append(dict(check='QR_orthogonality',error=ortherr,tolerance=1e-12,passed=ortherr<1e-12))
    reference=solve_ivp(lambda t,z:r.augmented_rhs(t,z,params),(0,2),z,method='DOP853',rtol=1e-12,atol=1e-13).y[:,-1]
    for h in [.01,.005]:
        actual=n.integrate_augmented_no_qr(z,params,h,2.);error=float(np.max(abs(actual-reference)))
        tests.append(dict(check=f'RK4_augmented_vs_DOP853_h{h}',error=error,tolerance=1e-5,passed=error<1e-5))
    fine=n.integrate_augmented_no_qr(z,params,.005,2.);coarse=n.integrate_augmented_no_qr(z,params,.01,2.)
    ratio=np.max(abs(coarse-reference))/np.max(abs(fine-reference));tests.append(dict(check='RK4_step_refinement_error_ratio',error=float(ratio),tolerance=8.,passed=ratio>8.))
    a=n.advance(x,np.eye(4),params,0.,.005,2.);b=r.advance_block(x,np.eye(4),params,0.,.005,400,100,20,2,100.)
    error=float(np.max(abs(a[0]-b[0])));tests.append(dict(check='state_optimized_vs_independent_RK4',error=error,tolerance=1e-10,passed=error<1e-10))
    error=float(np.max(abs(a[2]-b[2])));tests.append(dict(check='QR_spectrum_optimized_vs_independent_RK4',error=error,tolerance=1e-8,passed=error<1e-8))
    # Stable linear system with known real parts of all four eigenvalues.
    linear=np.array([.1,-1.,0.,2.,0.,.2,0.,1.]);x0=np.array([.1,0.,.2,0.]);xx,qq,_,_,code=n.advance(x0,np.eye(4),linear,0.,.01,300.)
    xx,qq,ll,_,code=n.advance(xx,qq,linear,300.,.01,1000.)
    analytic=np.sort(np.linalg.eigvals(r.state_jacobian(np.zeros(4),linear)).real)[::-1];observed=np.sort(ll/1000.)[::-1];error=float(np.max(abs(analytic-observed)))
    tests.append(dict(check='known_linear_full_spectrum',error=error,tolerance=.002,passed=error<.002 and code==0))
    # The old accepted cases are numerical calibration only; none enter the new dataset.
    data=g.load_npz(folder/'reference_bank.npz');inputs=[];class_accepted={c:0 for c in range(3)};class_matches=True
    for i,c in enumerate(data['y']):
        c=int(c);plan=dict(sample_id=f'reference_{i:02d}_class_{c}',attempt_number=i+1,block_id='reference_bank',physical_group_id='reference_bank',role='numerical_reference',domain='numerical_reference',parameters=data['parameters'][i].tolist(),initial_state=data['initial_state'][i].tolist())
        plan['plan_hash']=p.digest(dict(parameters=plan['parameters'],initial_state=plan['initial_state']));inputs.append(plan)
        start=time.perf_counter();record=g.attempt(plan,folder/('physics_'+g.NUMERIC_SHA[:12]))
        if record['status']=='accepted':
            class_accepted[c]+=int(record['class_id']==c);class_matches=class_matches and record['class_id']==c
        print('REFERENCE',i,c,record['status'],record['class_id'],'seconds',time.perf_counter()-start,flush=True)
    g.atomic_json(folder/'reference_plans.json',inputs)
    for c in range(3):tests.append(dict(check=f'at_least_one_verified_nonlinear_reference_class_{c}',error=class_accepted[c],tolerance=1,passed=class_accepted[c]>=1))
    tests.append(dict(check='accepted_reference_labels_match_independent_bank',error=0 if class_matches else 1,tolerance=0,passed=class_matches))
    import pandas as pd
    frame=pd.DataFrame(tests);frame.to_csv(folder/'numerical_checks.csv',index=False)
    result=dict(passed=bool(frame.passed.all()),numerical_source_sha256=g.NUMERIC_SHA,method='float64 RK4 plus two-pass modified Gram-Schmidt QR',
        independent_checks='analytic Jacobian, DOP853 state/tangent, LAPACK QR, known linear spectrum, independently previously verified nonlinear three-class cases',
        tests=tests,old_references_are_not_training_or_test_cases=True)
    g.atomic_json(folder/'numerical_gate.json',result);print(frame.to_string(index=False),flush=True)
    if not result['passed']:raise RuntimeError('Numerical gate failed; production generation blocked.')
    p.freeze_protocol();print('NUMERICAL GATE PASSED',flush=True)
if __name__=='__main__':main()
