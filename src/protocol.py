"""Predeclared family blocks, numerical truth and learning comparisons."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parent
SEED=2026111201
NUMERICAL=dict(h=.01,verification_h=.005,transient_time=300.,min_le_time=1000.,max_le_time=20000.,
    block_time=50.,decision_interval=250.,consecutive_checks=2,qr_interval=.5,sequence_dt=.1,
    sequence_lengths=[500,1500,3000],positive_tol=.002,threshold_sensitivity_factors=[.5,1.,2.],
    convergence_atol=.002,convergence_rtol=.1,trace_tol=2e-5,verification_atol=.003,verification_rtol=.1,
    checkpoint_interval=1000.,state_bound=100.)
PARAM_NAMES=['delta','alpha1','beta1','alpha2','beta2','k','gamma','omega']
RANGES=dict(delta=[.008,.16],alpha1=[.8,1.5],beta1=[.8,2.],alpha2=[-.8,-.1],beta2=[.8,2.],
    k=[.05,1.2],gamma=[.6,5.],omega=[.6,1.8])
LEARNING=dict(seeds=[42,123,2026],lengths=[500,1500,3000],batch_size=64,max_epochs=30,patience=8,
    min_delta=.0001,learning_rate=.001,weight_decay=.0001,label_smoothing=.03,dropout=.2,
    optimizer='AdamW',gradient_clip=1.,width=32,heads=4,layers=1,cnn_base=16,
    class_weighted=True,duplicate_balancing=False,torch_threads=1,
    initial_comparison_models=['cnn_transformer','full'],
    best_length_controls=['cnn_mlp','transformer_mlp','gru','lstm','cnn_spectral_gru','cnn_spectral_lstm','raw_time_cnn_transformer'],
    refinements=['per_window_normalization','noise_training'],
    selected_by='Maximum three-seed mean validation macro-F1; neutral argmax; no heldout-score tuning.',
    family_experiment='Matched-size and matched-class training subsets: concentrated versus broadly spread parameter blocks, 500-point windows, 3 seeds; diagnostic controls excluded from primary selection.',
    heldout='Every independent test/OOD prediction waits until the final primary selection and weight hashes are frozen.')

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def transform(p):
    p=np.asarray(p,float);out=np.empty_like(p)
    for j,name in enumerate(PARAM_NAMES):
        lo,hi=RANGES[name]
        out[...,j]=(np.log(p[...,j])-np.log(lo))/(np.log(hi)-np.log(lo)) if name=='delta' else (p[...,j]-lo)/(hi-lo)
    return out

def family_blocks():
    blocks=[];rng=np.random.default_rng(SEED)
    for di,ki in itertools.product(range(4),range(4)):
        pairs=list(itertools.product(range(4),range(4)));order=rng.permutation(16)
        nval=3 if (di+ki)%2==0 else 2
        roles={int(j):('train' if i<11 else 'validation' if i<11+nval else 'id_test') for i,j in enumerate(order)}
        for pair_index,(gi,wi) in enumerate(pairs):
            blocks.append(dict(block_id=f'main_d{di}_k{ki}_g{gi}_w{wi}',role=roles[pair_index],domain='main',
                cells=[di,ki,gi,wi],bins=[4,4,4,4],target_accepted=40,max_attempts=1024))
    for di,ki,gi,wi in itertools.product(range(4),range(2),range(4),range(4)):
        blocks.append(dict(block_id=f'ood_k_d{di}_k{ki}_g{gi}_w{wi}',role='ood_coupling',domain='ood_coupling',
            cells=[di,ki,gi,wi],bins=[4,2,4,4],target_accepted=12,max_attempts=1024))
    for side,ki,gi,wi in itertools.product(range(2),range(4),range(4),range(2)):
        blocks.append(dict(block_id=f'ood_delta_s{side}_k{ki}_g{gi}_w{wi}',role='ood_delta',domain='ood_delta',
            cells=[side,ki,gi,wi],bins=[1,4,4,2],delta_side=side,target_accepted=8,max_attempts=1024))
    # Scheduling is interleaved, not outcome-driven.
    order=np.random.default_rng(SEED+1).permutation(len(blocks))
    return [blocks[i] for i in order]

def block_plans(block):
    seed=int(digest(dict(seed=SEED,block=block['block_id']))[:8],16)
    points=qmc.Sobol(d=12,scramble=True,seed=seed).random_base2(10)
    previous=[]
    for i,u in enumerate(points):
        p=np.array([lo+(hi-lo)*u[j] for j,(lo,hi) in enumerate(RANGES.values())])
        di,ki,gi,wi=block['cells'];nd,nk,ng,nw=block['bins']
        # 15% guards at both ends of each coordinate cell leave a 30%-cell gap.
        vd=(di+.15+.7*u[0])/nd
        if block['domain']=='ood_delta':
            dlo,dhi=([.003,.006] if block['delta_side']==0 else [.18,.28]);vd=.15+.7*u[0]
            p[0]=np.exp(np.log(dlo)+vd*np.log(dhi/dlo))
        else:p[0]=np.exp(np.log(RANGES['delta'][0])+vd*np.log(RANGES['delta'][1]/RANGES['delta'][0]))
        klo,khi=([1.35,2.] if block['domain']=='ood_coupling' else RANGES['k'])
        p[5]=klo+(khi-klo)*(ki+.15+.7*u[5])/nk
        p[6]=.6+4.4*(gi+.15+.7*u[6])/ng
        p[7]=.6+1.2*(wi+.15+.7*u[7])/nw
        x=-2.5+5*u[8:12]
        # Sobol spacing is complemented by a deterministic within-block guard.
        point=transform(p)
        if previous and np.max(abs(np.asarray(previous)-point),axis=1).min()<.04:continue
        previous.append(point)
        yield dict(sample_id=f'{block["block_id"]}_a{i+1:04d}',attempt_number=i+1,block_id=block['block_id'],
            physical_group_id=block['block_id'],role=block['role'],domain=block['domain'],parameters=p.tolist(),
            initial_state=x.tolist(),plan_hash=digest(dict(parameters=p.tolist(),initial_state=x.tolist())),sampling='global_block_sobol_no_parent_jitter')

def full_protocol():
    blocks=family_blocks();targets={role:sum(b['target_accepted'] for b in blocks if b['role']==role) for role in ['train','validation','id_test','ood_coupling','ood_delta']}
    return dict(version='duffing_diverse_blocks_long_windows_v1',seed=SEED,parameter_ranges=RANGES,numerical=NUMERICAL,
        learning=LEARNING,blocks=blocks,accepted_targets=targets,main_target=10240,total_target=12288,
        grouping='One fixed damping/coupling/forcing block is one conservative parameter-family group. This is an operational grouping, not proof of distinct topological attractors.',
        split='176/40/40 main blocks assigned to training/validation/ID before any generation; no group may cross roles.',
        geometry='15% guard on each primary cell edge; at least 0.075 normalized-coordinate separation between different main blocks. Remaining stiffness coefficients and ICs cover their full stated ranges.',
        quota='Fixed accepted count per block, independent of class and model performance. Every rejection is retained. No forced labels.',
        longer_windows='Same endpoint and dt=0.1: final 500/1500/3000 points of each accepted 3000-point observation; one simulation stays in one split for every length.',
        observation_dtype='float32 after numerical acceptance; 18 features are computed from the quantized observed window promoted to float64.',
        old_data='No previous trajectory is used for training, normalization or model selection in this study.',
        weak_chaos='All numerically accepted weak cases retained. LE1<0.03 is diagnostic metadata, not a class boundary.',
        ood='Only Duffing: unseen coupling [1.35,2] or damping [0.003,0.006] / [0.18,0.28]. All classes are determined by independent numerical verification.',
        reviewer_scopes=['ground-truth spectrum','leakage and grouping','phase geometry and basins','18-feature dependence','required ablations','matched recurrent controls','noise 30/20/10 dB','unseen Duffing','latency including observation-duration limits','numerical and architecture consistency','reproducibility and resumption'])

def freeze_protocol():
    result=full_protocol();path=ROOT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=result:raise RuntimeError('Protocol changed; use a fresh study directory.')
    if not path.exists():path.write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':print(json.dumps(freeze_protocol()['accepted_targets'],indent=2))
