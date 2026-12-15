"""Unique-row Duffing development, controlled ablations, and resumable training."""
from pathlib import Path
import copy,hashlib,json,math,os,random,time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
import balanced_spectral_engine as base

ROOT=Path(__file__).resolve().parent
DEFAULT=dict(width=32,heads=4,layers=1,cnn_base=16,patch_size=5,normalization='layer',
    sequence_scaling='global',dropout=.2,learning_rate=.001,weight_decay=.0001,batch_size=64,
    label_smoothing=0.,class_weighted=True,feature_dim=18,spectral_transformer=True,
    model_name='full',view='raw',family_weighted=False,noise_training=False,
    physical_augmentation=False,multiscale=False)
BUDGET=dict(max_epochs=20,patience=6,min_delta=1e-4)

def setup_threads(n=2):
    torch.set_num_threads(n)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass

def load_data(root,config,device='cpu'):
    root=Path(root);view=config.get('view','raw');d=SimpleNamespace(root=root,device=torch.device(device))
    d.protocol=json.loads((root/'protocol.json').read_text())
    for role in ['train','validation']:
        for key in ['sequence','features']:setattr(d,role+'_'+key,np.load(root/f'{view}_{role}_{key}.npy',allow_pickle=False))
        for key in ['y','sample_id','groups','lyapunov']:setattr(d,role+'_'+key,np.load(root/f'{role}_{key}.npy',allow_pickle=False))
    d.original_train_n=len(d.train_y)
    if config.get('physical_augmentation',False):
        folder=root/'physical_augmentation'
        if not (folder/'complete.json').is_file():raise RuntimeError('Physical augmentation is incomplete.')
        for key in ['sequence','features']:
            setattr(d,'train_'+key,np.concatenate([getattr(d,'train_'+key),np.load(folder/f'{view}_{key}.npy')]))
        for key in ['y','sample_id','groups','lyapunov']:
            setattr(d,'train_'+key,np.concatenate([getattr(d,'train_'+key),np.load(folder/f'{key}.npy')]))
    if set(d.train_sample_id)&set(d.validation_sample_id):raise RuntimeError('Sample ID leakage.')
    if set(d.train_groups)&set(d.validation_groups):raise RuntimeError('Physical group leakage.')
    if len(np.unique(d.train_sample_id))!=len(d.train_y):raise RuntimeError('Training IDs duplicated.')
    d.tensors={r:tuple(torch.as_tensor(getattr(d,r+'_'+k),device=d.device) for k in ['sequence','features','y']) for r in ['train','validation']}
    counts=np.bincount(d.train_y,minlength=3)
    d.class_weights=torch.as_tensor(len(d.train_y)/(3*counts),dtype=torch.float32,device=d.device)
    weights=np.ones(len(d.train_y),dtype=np.float64)
    if config.get('class_weighted',True):weights*=len(weights)/(3*counts[d.train_y])
    if config.get('family_weighted',False):
        _,inverse,size=np.unique(d.train_groups,return_inverse=True,return_counts=True)
        weights/=np.sqrt(size[inverse])
        for c in range(3):
            mask=d.train_y==c
            target=len(d.train_y)/3 if config.get('class_weighted',True) else mask.sum()
            weights[mask]*=target/weights[mask].sum()
    d.sample_weights=torch.as_tensor(weights,dtype=torch.float32,device=d.device)
    if config.get('noise_training',False):
        if config.get('physical_augmentation',False):raise RuntimeError('Do not combine untested augmentation conditions.')
        d.noisy=[]
        for snr in [30,20]:
            d.noisy.append(tuple(torch.as_tensor(np.load(root/f'{view}_noise_{snr}_{k}.npy'),device=d.device) for k in ['sequence','features']))
    return d

class InceptionBlock(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.bottleneck=nn.Conv1d(channels,16,1,bias=False)
        self.branches=nn.ModuleList([nn.Conv1d(16,16,k,padding=k//2,bias=False) for k in [7,15,31]])
        self.pool=nn.Sequential(nn.MaxPool1d(3,stride=1,padding=1),nn.Conv1d(channels,16,1,bias=False))
        self.norm=nn.GroupNorm(8,64)
        self.skip=nn.Conv1d(channels,64,1,bias=False) if channels!=64 else nn.Identity()
    def forward(self,x):
        z=self.bottleneck(x)
        return torch.nn.functional.gelu(self.norm(torch.cat([b(z) for b in self.branches]+[self.pool(x)],1))+self.skip(x))

class BranchModel(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=copy.deepcopy(cfg);name=cfg['model_name']
        active={'cnn':('cnn',),'transformer':('transformer',),'mlp':('mlp',),
            'cnn_mlp':('cnn','mlp'),'transformer_mlp':('transformer','mlp'),
            'cnn_transformer':('cnn','transformer'),'full':('cnn','transformer','mlp')}
        self.active=active[name];reference=base.ParallelHybrid(cfg);dim=0
        if 'cnn' in self.active:
            self.cnn=reference.cnn
            if cfg.get('multiscale',False):
                self.cnn=nn.Sequential(InceptionBlock(4),nn.MaxPool1d(2),nn.Dropout(cfg['dropout']),
                    InceptionBlock(64),nn.MaxPool1d(2),nn.Dropout(cfg['dropout']),InceptionBlock(64),nn.AdaptiveAvgPool1d(1))
            dim+=4*cfg['cnn_base']
        if 'transformer' in self.active:
            for key in ['patch','position_dropout','transformer','temporal_norm']:setattr(self,key,getattr(reference,key))
            self.register_buffer('position',reference.position.clone());self.register_buffer('spectral_window',reference.spectral_window.clone());dim+=cfg['width']
        if 'mlp' in self.active:self.feature_net=reference.feature_net;dim+=32
        self.head=reference.head
        if dim!=4*cfg['cnn_base']+cfg['width']+32:
            self.head[0]=nn.Linear(dim,128)
    def forward(self,sequence,features):
        x=sequence.transpose(1,2);parts=[]
        if 'cnn' in self.active:parts.append(self.cnn(x).squeeze(-1))
        if 'transformer' in self.active:
            z=x
            if self.cfg.get('spectral_transformer',True):
                z=z-z.mean(-1,keepdim=True);power=torch.fft.rfft(z*self.spectral_window,dim=-1).abs().square()[:,:,1:]
                z=torch.log1p(1e4*power/power.sum(-1,keepdim=True).clamp_min(1e-12))
            tokens=self.position_dropout(self.patch(z).transpose(1,2)+self.position)
            parts.append(self.temporal_norm(self.transformer(tokens)).mean(1))
        if 'mlp' in self.active:parts.append(self.feature_net(features))
        return self.head(torch.cat(parts,1))

class RecurrentModel(nn.Module):
    """All 500 points retained in 100 nonoverlapping five-point tokens."""
    def __init__(self,cfg):
        super().__init__();self.uses_features=cfg['model_name'].endswith('_mlp');w=cfg['width'];drop=cfg['dropout']
        self.project=nn.Linear(20,w)
        recurrent=nn.GRU if cfg['model_name'].startswith('gru') else nn.LSTM
        self.recurrent=recurrent(w,w,num_layers=1,batch_first=True)
        if self.uses_features:
            self.feature_net=nn.Sequential(nn.Linear(18,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(drop))
        self.head=nn.Sequential(nn.Linear(2*w+(32 if self.uses_features else 0),128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(drop),
            nn.Linear(128,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,3))
    def forward(self,sequence,features):
        tokens=self.project(sequence.reshape(len(sequence),100,20));states,_=self.recurrent(tokens)
        parts=[states.mean(1),states[:,-1]]
        if self.uses_features:parts.append(self.feature_net(features))
        return self.head(torch.cat(parts,1))

def build_model(config):
    if config['model_name'].startswith(('gru','lstm')):return RecurrentModel(config)
    if config['model_name']=='full' and not config.get('multiscale',False):return base.ParallelHybrid(config)
    return BranchModel(config)

@torch.inference_mode()
def predict(d,model,role):
    model.eval();x,f,_=d.tensors[role];out=[]
    for start in range(0,len(x),128):out.append(model(x[start:start+128],f[start:start+128]).softmax(1).cpu().numpy())
    return np.concatenate(out)

def identity(d,cfg,seed,budget):
    return dict(config=cfg,seed=int(seed),budget=budget,dataset_sha256=d.protocol['dataset_sha256'],
        split_sha256=d.protocol['revised_split_sha256'],implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch=str(torch.__version__),device=d.device.type,duplicate_balancing=False)

def summarize(d,model,seed,cfg,best_epoch,epochs,folder,seconds):
    p=predict(d,model,'validation');train_p=predict(d,model,'train')[:d.original_train_n]
    score=base.metrics(d.validation_y,p);ts=base.metrics(d.train_y[:d.original_train_n],train_p)
    predicted=p.argmax(1);le=d.validation_lyapunov
    masks={'weak02_chaotic':(d.validation_y==1)&(le[:,0]<=.02),'weak03_chaotic':(d.validation_y==1)&(le[:,0]<.03),
        'small_LE2_hyper':(d.validation_y==2)&(le[:,1]<=.02)}
    row=dict(seed=int(seed),model=cfg['model_name'],view=cfg['view'],train_accuracy=ts['accuracy'],train_macro_f1=ts['macro_f1'],
        validation_accuracy=score.pop('accuracy'),validation_macro_f1=score.pop('macro_f1'),**score,
        best_epoch=int(best_epoch),epochs_completed=int(epochs),parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
        training_unique_simulations=len(d.train_y),original_training_simulations=d.original_train_n,compute_seconds=float(seconds),
        family_weighted=cfg.get('family_weighted',False),noise_training=cfg.get('noise_training',False),physical_augmentation=cfg.get('physical_augmentation',False))
    for name,mask in masks.items():row[name+'_correct']=int((mask&(predicted==(2 if name=='small_LE2_hyper' else 1))).sum());row[name+'_total']=int(mask.sum())
    base.write_csv(Path(folder)/'validation_predictions.csv',pd.DataFrame(dict(sample_id=d.validation_sample_id,y=d.validation_y,prediction=predicted,p_regular=p[:,0],p_chaotic=p[:,1],p_hyperchaotic=p[:,2])))
    base.write_json(Path(folder)/'metrics.json',row)
    return row

def train(data_root,cfg,seed,folder,budget=None,device='cpu'):
    setup_threads();budget=BUDGET if budget is None else budget;folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    d=load_data(data_root,cfg,device);ident=identity(d,cfg,seed,budget);run_id=base.canonical_hash(ident)
    if (folder/'complete.json').is_file():
        done=json.loads((folder/'complete.json').read_text())
        if done['run_id']!=run_id:raise RuntimeError('Completed experiment identity changed.')
        return json.loads((folder/'metrics.json').read_text())
    base.set_seed(seed);model=build_model(cfg).to(d.device);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-6)
    if cfg.get('family_weighted',False):criterion=nn.CrossEntropyLoss(reduction='none',label_smoothing=cfg.get('label_smoothing',0.))
    else:criterion=nn.CrossEntropyLoss(weight=d.class_weights if cfg.get('class_weighted',True) else None,label_smoothing=cfg.get('label_smoothing',0.))
    history=[];best_score=-1.;best_epoch=0;best_state=None;anchor=-1.;stale=0;first=0
    if (folder/'last.pt').is_file():
        saved=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if saved['run_id']!=run_id:raise RuntimeError('Resume settings differ.')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        history=saved['history'];best_score=saved['best_score'];best_epoch=saved['best_epoch'];best_state=saved['best_state'];anchor=saved['anchor'];stale=saved['stale'];first=saved['first']
        torch.set_rng_state(saved['torch_rng'])
        if d.device.type=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
    x,f,y=d.tensors['train']
    for epoch in range(first,budget['max_epochs']):
        if stale>=budget['patience']:break
        started=time.perf_counter();model.train();rng=np.random.default_rng(seed*100000+epoch);order=rng.permutation(len(y));loss_sum=0.
        for start in range(0,len(order),cfg['batch_size']):
            ix=torch.as_tensor(order[start:start+cfg['batch_size']],device=d.device);batch_x=x[ix];batch_f=f[ix]
            if cfg.get('noise_training',False):
                choose=rng.integers(0,3,len(ix));batch_x=batch_x.clone();batch_f=batch_f.clone()
                for j,(nx,nf) in enumerate(d.noisy,1):
                    mask=torch.as_tensor(choose==j,device=d.device);batch_x[mask]=nx[ix[mask]];batch_f[mask]=nf[ix[mask]]
            optimizer.zero_grad(set_to_none=True);losses=criterion(model(batch_x,batch_f),y[ix])
            loss=(losses*d.sample_weights[ix]).sum()/d.sample_weights[ix].sum() if cfg.get('family_weighted',False) else losses
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss.')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();loss_sum+=float(loss.detach())*len(ix)
        train_p=predict(d,model,'train')[:d.original_train_n];val_p=predict(d,model,'validation')
        ts=base.metrics(d.train_y[:d.original_train_n],train_p);vs=base.metrics(d.validation_y,val_p);scheduler.step(vs['macro_f1'])
        if vs['macro_f1']>best_score:
            best_score=vs['macro_f1'];best_epoch=epoch+1;best_state=copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
            base.write_torch(folder/'best.pt',dict(model=best_state,identity=ident,run_id=run_id,best_epoch=best_epoch))
        if vs['macro_f1']>anchor+budget['min_delta']:anchor=vs['macro_f1'];stale=0
        else:stale+=1
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(y),train_accuracy=ts['accuracy'],train_macro_f1=ts['macro_f1'],
            validation_accuracy=vs['accuracy'],validation_macro_f1=vs['macro_f1'],seconds=time.perf_counter()-started,
            optimizer_steps=int(math.ceil(len(y)/cfg['batch_size'])),learning_rate=optimizer.param_groups[0]['lr']))
        base.write_csv(folder/'history.csv',pd.DataFrame(history))
        base.write_torch(folder/'last.pt',dict(run_id=run_id,identity=ident,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            history=history,best_score=best_score,best_epoch=best_epoch,best_state=best_state,anchor=anchor,stale=stale,first=epoch+1,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if d.device.type=='cuda' else []))
        print(f"{cfg.get('candidate',cfg['model_name'])} seed={seed} epoch={epoch+1} trainF1={ts['macro_f1']:.4f} valF1={vs['macro_f1']:.4f} seconds={history[-1]['seconds']:.1f}",flush=True)
    model.load_state_dict(best_state);row=summarize(d,model,seed,cfg,best_epoch,len(history),folder,sum(h['seconds'] for h in history))
    base.write_json(folder/'complete.json',dict(run_id=run_id,identity=ident,training_sampling='every unique training row once per epoch',**row))
    return row

def import_reference(data_root,seed,folder):
    setup_threads();cfg=copy.deepcopy(DEFAULT);cfg['candidate']='reference';d=load_data(data_root,cfg)
    reference=ROOT.parent/'duffing_validation/package/reference_models/original_weighted'/f'seed_{seed}'
    cp=torch.load(reference/'best.pt',map_location='cpu',weights_only=True);model=build_model(cfg);model.load_state_dict(cp['model'])
    done=json.loads((reference/'complete.json').read_text());folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ident=identity(d,cfg,seed,BUDGET);rid=base.canonical_hash(ident)
    base.write_torch(folder/'best.pt',dict(model=cp['model'],identity=ident,run_id=rid,best_epoch=done['best_epoch']))
    history=pd.read_csv(reference/'history.csv');base.write_csv(folder/'history.csv',history)
    row=summarize(d,model,seed,cfg,done['best_epoch'],done['epochs_completed'],folder,history.seconds.sum())
    assert abs(row['validation_macro_f1']-done['validation_macro_f1'])<1e-12
    base.write_json(folder/'complete.json',dict(run_id=rid,identity=ident,reused_verified_reference=True,**row))
    return row
