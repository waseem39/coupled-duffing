"""Resumable FP32 training; validation-only selection; no test reads here."""
from pathlib import Path
from types import SimpleNamespace
import os,json,copy,hashlib,time,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score,f1_score,recall_score,roc_auc_score
import protocol as p
import models
from generate_dataset import atomic_json,atomic_npz,load_npz,sha
ROOT=p.ROOT;D=ROOT/'prepared'
def setup():
    torch.set_num_threads(p.LEARNING['torch_threads'])
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def config(model,length,**changes):
    result={k:copy.deepcopy(p.LEARNING[k]) for k in ['batch_size','max_epochs','patience','min_delta','learning_rate','weight_decay','label_smoothing','dropout','class_weighted']}
    result.update(model=model,length=length,token_cap=100,normalization='training_global',noise_training=False,class_block_weighted=False,subset='all');result.update(changes);return result
def standardize(x,scale,mode):
    x=x.astype(np.float32,copy=True)
    if mode=='per_window':
        mean=x.mean(1,keepdims=True);std=x.std(1,keepdims=True);return (x-mean)/np.maximum(std,1e-6)
    return ((x-scale['sequence_mean'])/scale['sequence_scale']).astype(np.float32)
def load_data(cfg):
    if not (D/'complete.json').exists():raise RuntimeError('Prepare and freeze the dataset first.')
    d=SimpleNamespace(cfg=cfg,signature=json.loads((D/'complete.json').read_text())['dataset_signature'])
    sp=load_npz(D/'split_indices.npz');d.scale=load_npz(D/f'scalers_{cfg["length"]}.npz');raw=np.load(D/'observed_3000.npy',mmap_mode='r');feats=np.load(D/'features_by_length.npy',mmap_mode='r')
    y=np.load(D/'y.npy');ids=np.load(D/'sample_id.npy');groups=np.load(D/'groups.npy');j=[500,1500,3000].index(cfg['length'])
    tr=sp['train']
    if cfg['subset']!='all':tr=load_npz(D/'family_control_indices.npz')[cfg['subset']]
    d.indices={'train':tr,'validation':sp['validation']};d.tensors={}
    for role,ix in d.indices.items():
        xx=standardize(raw[ix,-cfg['length']:],d.scale,cfg['normalization']);ff=((feats[ix,j]-d.scale['feature_mean'])/d.scale['feature_scale']).astype(np.float32)
        d.tensors[role]=(torch.from_numpy(xx),torch.from_numpy(ff),torch.from_numpy(y[ix]))
        setattr(d,role+'_y',y[ix]);setattr(d,role+'_ids',ids[ix]);setattr(d,role+'_groups',groups[ix])
    if set(d.train_ids)&set(d.validation_ids) or set(d.train_groups)&set(d.validation_groups):raise RuntimeError('Training/validation leakage.')
    counts=np.bincount(d.train_y,minlength=3);d.weights=torch.tensor(len(tr)/(3*counts[d.train_y]),dtype=torch.float32) if cfg['class_weighted'] else torch.ones(len(tr))
    if cfg.get('class_block_weighted',False):
        key=np.array([str(g)+'_class_'+str(c) for g,c in zip(d.train_groups,d.train_y)]);_,inverse,size=np.unique(key,return_inverse=True,return_counts=True)
        weights=d.weights.numpy()/np.sqrt(size[inverse])
        for c in range(3):
            mask=d.train_y==c;weights[mask]*=(len(tr)/3)/weights[mask].sum()
        d.weights=torch.tensor(weights,dtype=torch.float32)
    d.noisy=[]
    if cfg['noise_training']:
        folder=D/f'noise_training_{cfg["length"]}'
        if not (folder/'complete.json').exists():raise RuntimeError('Prepare paired observed-noise training views first.')
        for snr in [30,20]:
            nx=np.load(folder/f'sequence_{snr}.npy',mmap_mode='r');nf=np.load(folder/f'features_{snr}.npy')
            d.noisy.append((torch.from_numpy(standardize(nx,d.scale,cfg['normalization'])),torch.from_numpy(((nf-d.scale['feature_mean'])/d.scale['feature_scale']).astype(np.float32))))
    return d
def metrics(y,prob):
    pred=prob.argmax(1);n=np.bincount(y,minlength=3);rec=recall_score(y,pred,labels=[0,1,2],average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
        **{f'recall_{c}':float(rec[c]) if n[c] else None for c in range(3)},**{f'support_{c}':int(n[c]) for c in range(3)})
@torch.inference_mode()
def predict(model,x,f,batch=128):
    model.eval();out=[]
    for start in range(0,len(x),batch):out.append(model(x[start:start+batch],f[start:start+batch]).softmax(1).numpy())
    return np.concatenate(out)
def save_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');torch.save(value,temp);os.replace(temp,path)

def train(cfg,seed,folder):
    setup();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);d=load_data(cfg)
    identity=dict(cfg=cfg,seed=seed,dataset_signature=d.signature,model_source_sha256=sha(models.__file__),training_source_sha256=sha(__file__),torch=str(torch.__version__),device='cpu')
    run_id=p.digest(identity)
    if (folder/'complete.json').exists():
        info=json.loads((folder/'complete.json').read_text())
        if info['run_id']!=run_id:raise RuntimeError('Completed fit identity changed.')
        return info
    seed_all(seed);model=models.build(cfg);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=1e-6)
    criterion=nn.CrossEntropyLoss(reduction='none',label_smoothing=cfg['label_smoothing']);first=0;best=-1.;best_state=None;best_epoch=0;anchor=-1.;stale=0;history=[]
    if (folder/'last.pt').exists():
        a=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if a['run_id']!=run_id:raise RuntimeError('Resume identity changed.')
        model.load_state_dict(a['model']);opt.load_state_dict(a['optimizer']);scheduler.load_state_dict(a['scheduler']);torch.set_rng_state(a['torch_rng'])
        first=a['first'];best=a['best'];best_state=a['best_state'];best_epoch=a['best_epoch'];anchor=a['anchor'];stale=a['stale'];history=a['history']
    x,f,y=d.tensors['train']
    for epoch in range(first,cfg['max_epochs']):
        if stale>=cfg['patience']:break
        began=time.perf_counter();model.train();rng=np.random.default_rng(seed*100000+epoch);order=rng.permutation(len(y));loss_sum=0.
        for start in range(0,len(order),cfg['batch_size']):
            ix=torch.from_numpy(order[start:start+cfg['batch_size']]);xx=x[ix];ff=f[ix]
            if cfg['noise_training']:
                choice=rng.integers(0,3,len(ix));xx=xx.clone();ff=ff.clone()
                for j,(nx,nf) in enumerate(d.noisy,1):
                    mask=torch.from_numpy(choice==j);xx[mask]=nx[ix[mask]];ff[mask]=nf[ix[mask]]
            opt.zero_grad(set_to_none=True);losses=criterion(model(xx,ff),y[ix]);loss=(losses*d.weights[ix]).sum()/d.weights[ix].sum()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
            loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient norm.')
            opt.step();loss_sum+=float(loss.detach())*len(ix)
        tr=metrics(d.train_y,predict(model,*d.tensors['train'][:2]));val=metrics(d.validation_y,predict(model,*d.tensors['validation'][:2]));scheduler.step(val['macro_f1'])
        if val['macro_f1']>best:
            best=val['macro_f1'];best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict());save_torch(folder/'best.pt',dict(model=best_state,cfg=cfg,identity=identity,run_id=run_id,best_epoch=best_epoch))
        if val['macro_f1']>anchor+cfg['min_delta']:anchor=val['macro_f1'];stale=0
        else:stale+=1
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(y),train_accuracy=tr['accuracy'],train_macro_f1=tr['macro_f1'],validation_accuracy=val['accuracy'],validation_macro_f1=val['macro_f1'],seconds=time.perf_counter()-began,optimizer_steps=int(np.ceil(len(y)/cfg['batch_size'])),learning_rate=opt.param_groups[0]['lr']))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        save_torch(folder/'last.pt',dict(run_id=run_id,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),torch_rng=torch.get_rng_state(),first=epoch+1,best=best,best_state=best_state,best_epoch=best_epoch,anchor=anchor,stale=stale,history=history))
        print(f"{cfg['model']} T={cfg['length']} {cfg['normalization']} seed={seed} ep={epoch+1} valF1={val['macro_f1']:.4f} seconds={history[-1]['seconds']:.1f}",flush=True)
    model.load_state_dict(best_state);prob=predict(model,*d.tensors['validation'][:2]);train_prob=predict(model,*d.tensors['train'][:2]);val=metrics(d.validation_y,prob);tr=metrics(d.train_y,train_prob)
    atomic_npz(folder/'validation_predictions.npz',dict(probability=prob,y=d.validation_y,sample_id=d.validation_ids,physical_group_id=d.validation_groups))
    result=dict(run_id=run_id,cfg=cfg,seed=seed,best_epoch=best_epoch,epochs_completed=len(history),parameters=sum(q.numel() for q in model.parameters()),training_rows=len(d.train_y),training_blocks=len(set(d.train_groups)),
        train_accuracy=tr['accuracy'],train_macro_f1=tr['macro_f1'],validation_accuracy=val['accuracy'],validation_macro_f1=val['macro_f1'],validation_recalls=[val[f'recall_{c}'] for c in range(3)],training_seconds=sum(r['seconds'] for r in history),best_checkpoint_sha256=sha(folder/'best.pt'))
    atomic_json(folder/'complete.json',result);return result
