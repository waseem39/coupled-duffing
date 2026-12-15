"""Fixed physics-only damping, IC and coupling diagnostics; not training data."""
from pathlib import Path
import json,itertools
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import numpy as np
import pandas as pd
import protocol as p
import generate_dataset as g
ROOT=p.ROOT;OUT=ROOT/'diagnostics'
def choose(frame,role,c,n):
    a=frame[frame.role.eq(role)&frame.class_id.eq(c)].sort_values(['physical_group_id','sample_id'])
    return a.drop_duplicates('physical_group_id').head(n)
def parent_arrays(row):
    a=g.load_npz(ROOT/row.block_file);i=int(row.block_row);return a['parameters'][i],a['initial_state'][i]
def plan(kind,parent,parameters,initial,number,extra):
    value=dict(sample_id=f'{kind}_{number:04d}',attempt_number=number,block_id=kind+'_'+str(parent.sample_id),physical_group_id=str(parent.physical_group_id),role=kind,domain='related_physics_diagnostic',parameters=np.asarray(parameters).tolist(),initial_state=np.asarray(initial).tolist(),parent_sample_id=str(parent.sample_id),parent_role=str(parent.role),parent_class=int(parent.class_id),**extra)
    value['plan_hash']=p.digest(dict(parameters=value['parameters'],initial_state=value['initial_state']));return value
def worker(a):return g.attempt(a,OUT/a['role'])
def main():
    OUT.mkdir(exist_ok=True);frame=pd.read_csv(ROOT/'prepared/manifest.csv');plans=[];counter=0
    for c in range(3):
        for _,row in choose(frame,'id_test',c,20).iterrows():
            params,ic=parent_arrays(row)
            for factor in [.5,2.]:
                counter+=1;pp=params.copy();pp[0]*=factor;plans.append(plan('delta_stress',row,pp,ic,counter,dict(delta_factor=factor,parent_delta=float(params[0]))))
    counter=0
    for role,c in itertools.product(['train','id_test'],range(3)):
        row=choose(frame,role,c,1).iloc[0];params,ic=parent_arrays(row)
        for i,x1 in enumerate([-2.5,0.,2.5]):
            for j,x2 in enumerate([-2.5,0.,2.5]):
                counter+=1;plans.append(plan('basin_grid',row,params,[x1,0.,x2,0.],counter,dict(grid_i=i,grid_j=j)))
    row=choose(frame,'train',2,1).iloc[0];params,ic=parent_arrays(row)
    for i,k in enumerate(np.linspace(.05,2.,40)):
        pp=params.copy();pp[5]=k;plans.append(plan('coupling_slice',row,pp,ic,i+1,dict(coupling_k=float(k))))
    protocol=dict(plans=plans,no_training_or_selection_use=True,independent_test=False,
        delta_stress='20 distinct heldout parent groups per original class; damping multiplied by 0.5 and 2 with all other parameters and IC fixed; labels independently rechecked.',
        basins='Six parameter vectors, fixed 3x3 displacement grid at zero velocities. Coarse slice, not a complete basin map.',
        sweep='One training-selected parameter vector, 40 independent restarts across coupling; no universal regime boundaries or crisis claims.',
        metadata_selection='Deterministic IDs and class/group coverage only; no prediction correctness used.')
    path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=g.safe(protocol):raise RuntimeError('Physics diagnostic plan changed.')
    g.atomic_json(path,protocol)
    g.num.advance(np.array([.1,0.,.2,0.]),np.eye(4),np.array([.03,1.,1.,-.5,1.,.5,2.,1.]),0.,.01,1.)
    records=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as pool:
        for f in as_completed([pool.submit(worker,a) for a in plans]):records.append(f.result())
    records=sorted(records,key=lambda a:(a['role'],a['attempt_number']));g.atomic_json(OUT/'attempt_records.json',records)
    for role in ['delta_stress','basin_grid','coupling_slice']:
        subset=[r for r in records if r['role']==role];good=[r for r in subset if r['status']=='accepted'];arrays=[]
        for r in good:arrays.append(g.load_npz(OUT/role/'blocks'/r['block_id']/'attempts'/r['sample_id']/'sample.npz'))
        if arrays:
            data={key:np.stack([a[key] for a in arrays]) for key in ['X_long','X_features','y','lyapunov','parameters','initial_state']}
            data.update(sample_id=np.array([r['sample_id'] for r in good]),physical_group_id=np.array([r['physical_group_id'] for r in good]),parent_sample_id=np.array([r['parent_sample_id'] for r in good]))
            g.atomic_npz(OUT/f'{role}.npz',data)
        g.atomic_json(OUT/role/'summary.json',dict(attempts=len(subset),accepted=len(good),class_counts=np.bincount([r['class_id'] for r in good],minlength=3),statuses=pd.Series([r['status'] for r in subset]).value_counts().to_dict(),independent_test=False,selection_use=False))
    g.atomic_json(OUT/'complete.json',dict(attempts=len(records),accepted=sum(r['status']=='accepted' for r in records),used_for_training=False,independent_test=False))
    print('PHYSICS DIAGNOSTICS COMPLETE',json.loads((OUT/'complete.json').read_text()),flush=True)
if __name__=='__main__':main()
