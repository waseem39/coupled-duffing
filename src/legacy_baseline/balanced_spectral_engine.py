"""Bounded validation-only search on verified Duffing development data."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy, hashlib, json, math, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    f1_score, recall_score, precision_score, confusion_matrix, log_loss)

CLASS_NAMES = ['Regular', 'Chaotic', 'Hyperchaotic']

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)

def write_csv(path, frame):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix('.csv.pending');frame.to_csv(temporary,index=False);temporary.replace(path)

def write_torch(path, value):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix('.pt.pending');torch.save(value,temporary);temporary.replace(path)

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)

def metrics(y, probability):
    probability=np.asarray(probability,dtype=np.float64)
    probability/=probability.sum(axis=1,keepdims=True)
    prediction=probability.argmax(1)
    recall=recall_score(y,prediction,labels=[0,1,2],average=None,zero_division=0)
    precision=precision_score(y,prediction,labels=[0,1,2],average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(y,prediction)),
        balanced_accuracy=float(balanced_accuracy_score(y,prediction)),
        macro_f1=float(f1_score(y,prediction,labels=[0,1,2],average='macro',zero_division=0)),
        log_loss=float(log_loss(y,probability,labels=[0,1,2])),
        regular_recall=float(recall[0]),chaotic_recall=float(recall[1]),hyperchaotic_recall=float(recall[2]),
        regular_precision=float(precision[0]),chaotic_precision=float(precision[1]),hyperchaotic_precision=float(precision[2]))

class DevelopmentData:
    def __init__(self, path, device='cpu'):
        self.root=Path(path);self.device=torch.device(device)
        self.protocol=json.loads((self.root/'protocol.json').read_text())
        for role in ['train','validation']:
            for key in ['sequence','features','y','sample_id','groups','lyapunov']:
                setattr(self,role+'_'+key,np.load(self.root/f'{role}_{key}.npy',allow_pickle=False))
        if set(self.train_groups)&set(self.validation_groups):raise RuntimeError('Development group overlap.')
        if set(self.train_sample_id)&set(self.validation_sample_id):raise RuntimeError('Development ID overlap.')
        self.tensors={role:tuple(torch.as_tensor(getattr(self,role+'_'+key),device=self.device)
            for key in ['sequence','features','y']) for role in ['train','validation']}
        counts=np.bincount(self.train_y,minlength=3)
        self.class_weights=torch.as_tensor(len(self.train_y)/(3*counts),dtype=torch.float32,device=self.device)

def channel_norm(channels, mode):
    return nn.BatchNorm1d(channels) if mode=='batch' else nn.GroupNorm(min(8,channels),channels)

def dense_norm(width, mode):
    return nn.BatchNorm1d(width) if mode=='batch' else nn.LayerNorm(width)

class ParallelHybrid(nn.Module):
    """Three branches: raw CNN, patch Transformer, and observed-feature MLP."""
    def __init__(self, cfg):
        super().__init__();self.cfg=copy.deepcopy(cfg)
        width,drop,norm=cfg['width'],cfg['dropout'],cfg['normalization']
        base=cfg.get('cnn_base',16)
        cnn=[];previous=4
        for j,(size,kernel) in enumerate(zip([base,2*base,4*base],[7,5,3])):
            cnn.extend([nn.Conv1d(previous,size,kernel,padding=kernel//2),channel_norm(size,norm),nn.GELU()])
            cnn.extend([nn.MaxPool1d(2),nn.Dropout(drop)] if j<2 else [nn.AdaptiveAvgPool1d(1)])
            previous=size
        self.cnn=nn.Sequential(*cnn)
        self.patch=nn.Conv1d(4,width,cfg['patch_size'],stride=cfg['patch_size'])
        length=(250 if cfg.get('spectral_transformer',False) else 500)//cfg['patch_size']
        self.register_buffer('spectral_window',torch.hann_window(500,periodic=False).view(1,1,500))
        position=torch.arange(length).float().unsqueeze(1)
        frequency=torch.exp(torch.arange(0,width,2).float()*(-math.log(10000.)/width))
        pe=torch.zeros(length,width);pe[:,0::2]=torch.sin(position*frequency);pe[:,1::2]=torch.cos(position*frequency)
        self.register_buffer('position',pe.unsqueeze(0))
        self.position_dropout=nn.Dropout(drop)
        encoder=nn.TransformerEncoderLayer(width,cfg['heads'],dim_feedforward=4*width,
            dropout=drop,activation='gelu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(encoder,cfg['layers'],enable_nested_tensor=False)
        self.temporal_norm=nn.LayerNorm(width)
        self.feature_net=nn.Sequential(nn.Linear(cfg.get("feature_dim",18),64),dense_norm(64,norm),nn.GELU(),nn.Dropout(drop),
            nn.Linear(64,32),dense_norm(32,norm),nn.GELU(),nn.Dropout(drop))
        self.head=nn.Sequential(nn.Linear(4*base+width+32,128),dense_norm(128,norm),nn.GELU(),nn.Dropout(drop),
            nn.Linear(128,64),dense_norm(64,norm),nn.GELU(),nn.Dropout(drop),nn.Linear(64,3))

    def forward(self, sequence, features):
        if self.cfg['sequence_scaling']=='per_window':
            sequence=(sequence-sequence.mean(1,keepdim=True))/sequence.std(1,keepdim=True,unbiased=False).clamp_min(1e-5)
        sequence=sequence.transpose(1,2)
        cnn=self.cnn(sequence).squeeze(-1)
        transformer_input=sequence
        if self.cfg.get('spectral_transformer',False):
            centered=sequence-sequence.mean(-1,keepdim=True)
            power=torch.fft.rfft(centered*self.spectral_window,dim=-1).abs().square()[:,:,1:]
            transformer_input=torch.log1p(1e4*power/power.sum(-1,keepdim=True).clamp_min(1e-12))
        tokens=self.position_dropout(self.patch(transformer_input).transpose(1,2)+self.position)
        temporal=self.temporal_norm(self.transformer(tokens)).mean(1)
        return self.head(torch.cat([cnn,temporal,self.feature_net(features)],dim=1))

@torch.inference_mode()
def predict(data, model, role, batch_size=128):
    model.eval();x,f,_=data.tensors[role];out=[]
    for start in range(0,len(x),batch_size):
        out.append(model(x[start:start+batch_size],f[start:start+batch_size]).float().softmax(1).cpu().numpy())
    return np.concatenate(out)

def training_pool_indices(data, cfg, seed):
    y=data.train_y
    counts=np.bincount(y,minlength=3)
    target=int(counts.max())
    mode=cfg.get('training_sampling','original')
    rng=np.random.RandomState(int(seed))
    if mode=='original':
        pool=np.arange(len(y),dtype=np.int64)
    elif mode in ['random_oversampling','unbalanced_update_matched']:
        if mode=='random_oversampling':
            quotas=np.full(3,target,dtype=int)
        else:
            raw=3*target*counts/counts.sum()
            quotas=np.floor(raw).astype(int)
            rank=np.argsort(-(raw-quotas),kind='stable')
            quotas[rank[:3*target-quotas.sum()]]+=1
        parts=[]
        for c,quota in enumerate(quotas):
            original=np.flatnonzero(y==c)
            extra=rng.choice(original,size=int(quota-len(original)),replace=True)
            parts.append(np.r_[original,extra])
        pool=np.concatenate(parts).astype(np.int64)
    elif mode=='paper_bootstrap':
        from sklearn.utils import resample
        pool=np.concatenate([resample(np.flatnonzero(y==c),replace=True,n_samples=target,random_state=int(seed)) for c in range(3)]).astype(np.int64)
    else:
        raise ValueError('Unknown training_sampling: '+mode)
    if not np.isin(pool,np.arange(len(y))).all():raise RuntimeError('Sampler used a non-training row.')
    if set(data.train_sample_id[pool])&set(data.validation_sample_id):raise RuntimeError('Sampler crossed validation IDs.')
    if mode in ['random_oversampling','paper_bootstrap'] and len(set(np.bincount(y[pool],minlength=3)))!=1:
        raise RuntimeError('Requested balanced training class counts differ.')
    return pool


def train_candidate(data, cfg, seed, folder, budget, stage='pilot'):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(config=cfg,seed=int(seed),budget=budget,stage=stage,
        dataset_sha256=data.protocol['dataset_sha256'],split_sha256=data.protocol['revised_split_sha256'],
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),backend=data.device.type)
    run_id=canonical_hash(identity)
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text())
        if done['run_id']!=run_id:raise RuntimeError('Completed candidate settings changed; choose a new folder.')
        print('Reuse:',stage,cfg['candidate'],seed,flush=True);return done
    set_seed(seed);model=ParallelHybrid(cfg).to(data.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-6)
    criterion=nn.CrossEntropyLoss(weight=data.class_weights if cfg.get('class_weighted',True) else None,
                                 label_smoothing=cfg.get('label_smoothing',0.))
    x,f,y=data.tensors['train'];history=[];best_score=-1.;best_epoch=0;best_state=None
    pool=training_pool_indices(data,cfg,seed)
    sampled_y=data.train_y[pool]
    map_path=folder/'training_sampling_map.npz'
    temporary=map_path.with_suffix('.npz.pending')
    with temporary.open('wb') as output:
        np.savez_compressed(output,local_training_index=pool,sample_id=data.train_sample_id[pool],
            physical_group_id=data.train_groups[pool],class_id=sampled_y)
    temporary.replace(map_path)
    sampling_audit=dict(method=cfg.get('training_sampling','original'),seed=int(seed),
        original_counts=np.bincount(data.train_y,minlength=3).tolist(),
        sampled_counts=np.bincount(sampled_y,minlength=3).tolist(),
        original_unique_simulations=len(data.train_y),draws_each_epoch=len(pool),unique_sampled_simulations=len(np.unique(pool)),
        physical_groups_seen=len(np.unique(data.train_groups[pool])),
        all_original_training_cases_retained=len(np.unique(pool))==len(data.train_y),
        training_only=True,validation_rows_sampled=0,scalers_fit_on_original_unique_training_rows=True,
        class_weighted=bool(cfg.get('class_weighted',True)),
        weak02_draws=int(((sampled_y==1)&(data.train_lyapunov[pool,0]<=.02)).sum()),
        weak03_draws=int(((sampled_y==1)&(data.train_lyapunov[pool,0]<.03)).sum()))
    write_json(folder/'sampling_audit.json',sampling_audit)
    anchor=-1.;stale=0;first_epoch=0
    if (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if state['run_id']!=run_id:raise RuntimeError('Resume identity differs.')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        history=state['history'];best_score=state['best_score'];best_epoch=state['best_epoch'];best_state=state['best_model']
        anchor=state['anchor'];stale=state['stale'];first_epoch=state['completed_epochs']
        torch.set_rng_state(state['torch_rng'])
        if data.device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        print('Resume:',cfg['candidate'],seed,first_epoch,flush=True)
    for epoch in range(first_epoch,budget['max_epochs']):
        if stale>=budget['patience']:break
        started=time.perf_counter();model.train();objective=0.;seen=0
        order=np.random.default_rng(int(seed)*100000+epoch).permutation(pool)
        batch_size=cfg['batch_size']
        # A singleton final batch is merged with its predecessor for BatchNorm.
        chunks=[order[i:i+batch_size] for i in range(0,len(order),batch_size)]
        if len(chunks)>1 and len(chunks[-1])==1:
            tail=chunks.pop();chunks[-1]=np.r_[chunks[-1],tail]
        for ids in chunks:
            take=torch.as_tensor(ids,device=data.device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[take],f[take]);loss=criterion(logits,y[take])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            objective+=float(loss.detach())*len(ids);seen+=len(ids)
        train_p=predict(data,model,'train');val_p=predict(data,model,'validation')
        train_scores=metrics(data.train_y,train_p);scores=metrics(data.validation_y,val_p)
        scheduler.step(scores['macro_f1'])
        # Checkpoint selection records every actual F1 improvement.
        if scores['macro_f1']>best_score:
            best_score=scores['macro_f1'];best_epoch=epoch+1
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        # min_delta affects patience only, not which best checkpoint is kept.
        if scores['macro_f1']>anchor+budget['min_delta']:anchor=scores['macro_f1'];stale=0
        else:stale+=1
        history.append(dict(epoch=epoch+1,optimization_loss=objective/seen,
            train_accuracy=train_scores['accuracy'],train_macro_f1=train_scores['macro_f1'],train_eval_loss=train_scores['log_loss'],
            validation_accuracy=scores['accuracy'],validation_macro_f1=scores['macro_f1'],validation_eval_loss=scores['log_loss'],
            regular_recall=scores['regular_recall'],chaotic_recall=scores['chaotic_recall'],hyperchaotic_recall=scores['hyperchaotic_recall'],
            seconds=time.perf_counter()-started,learning_rate=optimizer.param_groups[0]['lr'],optimizer_steps=len(chunks),training_draws=len(order)))
        write_torch(folder/'last.pt',dict(run_id=run_id,identity=identity,completed_epochs=epoch+1,
            model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),history=history,
            best_score=best_score,best_epoch=best_epoch,best_model=best_state,anchor=anchor,stale=stale,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if data.device.type=='cuda' else []))
        write_csv(folder/'history.csv',pd.DataFrame(history))
        print(f"{stage} {cfg['candidate']} seed={seed} epoch={epoch+1}/{budget['max_epochs']} train_F1={train_scores['macro_f1']:.4f} val_F1={scores['macro_f1']:.4f} R/C/H={scores['regular_recall']:.3f}/{scores['chaotic_recall']:.3f}/{scores['hyperchaotic_recall']:.3f} {history[-1]['seconds']:.1f}s",flush=True)
    model.load_state_dict(best_state)
    train_p=predict(data,model,'train');val_p=predict(data,model,'validation')
    train_scores=metrics(data.train_y,train_p);scores=metrics(data.validation_y,val_p)
    pred=val_p.argmax(1);weak03=(data.validation_y==1)&(data.validation_lyapunov[:,0]<.03)
    weak02=(data.validation_y==1)&(data.validation_lyapunov[:,0]<=.02)
    small_h=(data.validation_y==2)&(data.validation_lyapunov[:,1]<=.02)
    matrix=confusion_matrix(data.validation_y,pred,labels=[0,1,2])
    predictions=pd.DataFrame(dict(sample_id=data.validation_sample_id,physical_group_id=data.validation_groups,
        actual_class=data.validation_y,predicted_class=pred,p_regular=val_p[:,0],p_chaotic=val_p[:,1],p_hyperchaotic=val_p[:,2]))
    write_csv(folder/'validation_predictions.csv',predictions)
    write_json(folder/'confusion_matrix.json',dict(class_order=CLASS_NAMES,counts=matrix.tolist()))
    write_torch(folder/'best.pt',dict(run_id=run_id,identity=identity,model=best_state,best_epoch=best_epoch))
    result=dict(run_id=run_id,candidate=cfg['candidate'],seed=int(seed),stage=stage,config=cfg,budget=budget,
        best_epoch=best_epoch,epochs_completed=len(history),parameters=sum(p.numel() for p in model.parameters()),
        train_accuracy=train_scores['accuracy'],train_macro_f1=train_scores['macro_f1'],
        validation_accuracy=scores['accuracy'],validation_macro_f1=scores['macro_f1'],
        balanced_accuracy=scores['balanced_accuracy'],regular_recall=scores['regular_recall'],chaotic_recall=scores['chaotic_recall'],
        hyperchaotic_recall=scores['hyperchaotic_recall'],weak03_correct=int((weak03&(pred==1)).sum()),weak03_total=int(weak03.sum()),
        weak02_correct=int((weak02&(pred==1)).sum()),weak02_total=int(weak02.sum()),small_LE2_hyper_correct=int((small_h&(pred==2)).sum()),
        small_LE2_hyper_total=int(small_h.sum()),compute_seconds=float(sum(h['seconds'] for h in history)),
        final_tests_evaluated=False,training_sampling=cfg.get('training_sampling','original'),sampling_audit=sampling_audit,optimizer_updates_total=int(sum(h['optimizer_steps'] for h in history)),steps_each_epoch=int(math.ceil(len(pool)/cfg['batch_size'])))
    write_json(folder/'complete.json',result)
    return result

def candidate_settings():
    base=dict(width=32,heads=4,layers=1,cnn_base=16,patch_size=5,normalization='layer',sequence_scaling='global',
              dropout=.2,learning_rate=1e-3,weight_decay=1e-4,batch_size=64,label_smoothing=0.,class_weighted=True)
    changes=[dict(normalization='batch'),dict(),dict(learning_rate=3e-4),dict(dropout=.35,weight_decay=1e-3),
             dict(sequence_scaling='per_window'),dict(width=64,patch_size=10,learning_rate=5e-4,weight_decay=1e-3),
             dict(patch_size=10),dict(label_smoothing=.05)]
    return [dict(base,**change,candidate=f'c{i:02d}') for i,change in enumerate(changes)]


def enhanced_data(path,feature_dim=18,device='cpu'):
    data=DevelopmentData(path,device)
    if feature_dim==82:
        for role in ['train','validation']:
            value=np.load(Path(path)/f'{role}_features82.npy',allow_pickle=False)
            setattr(data,role+'_features',value)
            x,_,y=data.tensors[role]
            data.tensors[role]=(x,torch.as_tensor(value,device=data.device),y)
    elif feature_dim!=18:
        raise ValueError('Unsupported feature dimension.')
    return data
