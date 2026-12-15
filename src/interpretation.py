"""Observed geometry, fixed physics diagnostics and genuine full-model importance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from scipy.stats import wasserstein_distance
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score,roc_auc_score
import protocol as p
import learning as l
import models
import numeric_reference as ref
from generate_dataset import atomic_json,load_npz
ROOT=p.ROOT;D=ROOT/'prepared';OUT=ROOT/'interpretation';FIG=OUT/'figures'
NAMES=['Regular','Chaotic','Hyperchaotic'];COLORS=['#276FBF','#D97824','#7B4AB5']
def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close(fig)
def phase_geometry():
    OUT.mkdir(exist_ok=True);raw=np.load(D/'observed_3000.npy',mmap_mode='r');frame=pd.read_csv(D/'manifest.csv');sp=load_npz(D/'split_indices.npz');y=np.load(D/'y.npy');ids=np.load(D/'sample_id.npy');groups=np.load(D/'groups.npy');rng=np.random.default_rng(p.SEED+900)
    selected=[];distances=[]
    for label,roles in [('main',['train','validation','id_test']),('unseen',['train','ood_coupling','ood_delta'])]:
        for axes,projection in [((0,1),'x1_v1'),((0,2),'x1_x2')]:
            fig,axs=plt.subplots(3,3,figsize=(12,9),layout='constrained')
            for c in range(3):
                for j,role in enumerate(roles):
                    indices=sp[role];indices=indices[y[indices]==c];chosen=[];seen=set()
                    for idx in indices[np.argsort(ids[indices])]:
                        if groups[idx] in seen:continue
                        seen.add(groups[idx]);chosen.append(idx)
                        if len(chosen)==3:break
                    ax=axs[c,j]
                    for idx in chosen:
                        a=raw[idx];ax.plot(a[:,axes[0]],a[:,axes[1]],color=COLORS[c],lw=.4,alpha=.55)
                        if projection=='x1_v1':selected.append(dict(display=label,role=role,class_name=NAMES[c],sample_id=ids[idx],physical_group_id=groups[idx],**{f'LE{k+1}':frame.iloc[idx][f'LE{k+1}'] for k in range(4)}))
                    ax.set_title(f'{role}: {NAMES[c]}\n{len(indices)} cases',fontsize=10);ax.set_xlabel('x1');ax.set_ylabel('v1' if projection=='x1_v1' else 'x2');ax.grid(alpha=.15)
            save(fig,f'phase_{label}_{projection}')
    for c in range(3):
        for axes,projection in [((0,1),'x1_v1'),((0,2),'x1_x2')]:
            tr=sp['train'][y[sp['train']]==c];flat=rng.choice(len(tr)*3000,size=min(10000,len(tr)*3000),replace=False);a=raw[tr[flat//3000],flat%3000][:,axes].astype(float);mean=a.mean(0);std=np.maximum(a.std(0),1e-12);a=(a-mean)/std
            directions=rng.normal(size=(32,2));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
            for role in ['validation','id_test','ood_coupling','ood_delta']:
                ii=sp[role][y[sp[role]]==c]
                if not len(ii):continue
                flat=rng.choice(len(ii)*3000,size=min(10000,len(ii)*3000),replace=False);b=(raw[ii[flat//3000],flat%3000][:,axes].astype(float)-mean)/std
                distances.append(dict(role=role,class_name=NAMES[c],projection=projection,heldout_trajectories=len(ii),training_points=len(a),heldout_points=len(b),
                    centroid_distance=float(np.linalg.norm(a.mean(0)-b.mean(0))),covariance_distance=float(np.linalg.norm(np.cov(a.T)-np.cov(b.T))),sliced_wasserstein=float(np.mean([wasserstein_distance(a@v,b@v) for v in directions]))))
    pd.DataFrame(selected).to_csv(OUT/'phase_examples_and_spectra.csv',index=False);pd.DataFrame(distances).to_csv(OUT/'phase_space_distances.csv',index=False)
    # Effective supervised block coverage is distinct from a topological family count.
    rows=[]
    for role in ['train','validation','id_test','ood_coupling','ood_delta']:
        for c in range(3):
            ix=sp[role][y[sp[role]]==c];_,counts=np.unique(groups[ix],return_counts=True);prob=counts/counts.sum()
            rows.append(dict(role=role,class_name=NAMES[c],cases=len(ix),blocks=len(counts),largest_block_fraction=float(prob.max()),effective_blocks_simpson=float(1/np.sum(prob**2)),effective_blocks_entropy=float(np.exp(-np.sum(prob*np.log(prob))))))
    pd.DataFrame(rows).to_csv(OUT/'effective_parameter_block_coverage.csv',index=False)
    for length,j in [(500,0),(3000,2)]:
        features=np.load(D/'features_by_length.npy')[:,j];scale=load_npz(D/f'scalers_{length}.npz');z=(features-scale['feature_mean'])/scale['feature_scale'];pca=PCA(n_components=2,random_state=42).fit(z[sp['train']]);zz=pca.transform(z)
        fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for ax,role in zip(axs,['train','id_test','ood_all']):
            for c in range(3):
                ix=sp[role][y[sp[role]]==c];ix=ix[rng.choice(len(ix),min(1000,len(ix)),replace=False)];ax.scatter(zz[ix,0],zz[ix,1],s=7,alpha=.4,color=COLORS[c],label=NAMES[c])
            ax.set_title(role);ax.set_xlabel(f'PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)');ax.set_ylabel(f'PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)');ax.grid(alpha=.15)
        axs[-1].legend(fontsize=8);save(fig,f'observed_feature_geometry_{length}')
    atomic_json(OUT/'geometry_scope.json',dict(selection='First three sample IDs from distinct blocks per class/role, independent of model predictions.',
        phase_observation_length=3000,distances='Class-specific training-sampled point normalization, 32 fixed directions and at most 10000 temporally correlated points per role.',
        family_interpretation='Parameter blocks and effective block counts quantify sampling coverage. They are not a certified count of topologically different attractors; PCA and phase-space distances do not prove invariant learning.'))

def physics_figures():
    records=json.loads((ROOT/'diagnostics/attempt_records.json').read_text());grid=[r for r in records if r['role']=='basin_grid'];fig,axs=plt.subplots(2,3,figsize=(11,7),layout='constrained');cmap=ListedColormap(['#aaaaaa']+COLORS)
    for i,(role,c) in enumerate([(r,c) for r in ['train','id_test'] for c in range(3)]):
        a=np.full((3,3),-1);ax=axs[i//3,i%3]
        for record in grid:
            if record['parent_role']==role and record['parent_class']==c:a[record['grid_i'],record['grid_j']]=record['class_id'] if record['status']=='accepted' else -1
        ax.imshow(a.T,origin='lower',cmap=cmap,norm=BoundaryNorm([-1.5,-.5,.5,1.5,2.5],4))
        for x in range(3):
            for y in range(3):ax.text(x,y,['?','R','C','H'][a[x,y]+1],ha='center',va='center',color='white' if a[x,y]>=0 else 'black')
        ax.set_xticks(range(3),[-2.5,0,2.5]);ax.set_yticks(range(3),[-2.5,0,2.5]);ax.set_xlabel('Initial x1');ax.set_ylabel('Initial x2');ax.set_title(f'{role}: parent {NAMES[c]}',fontsize=10)
    save(fig,'initial_condition_regime_grid')
    curve=[];peaks=[]
    for r in records:
        if r['role']!='coupling_slice':continue
        row=dict(k=r['coupling_k'],status=r['status'],class_id=r['class_id'])
        if r['status']=='accepted':
            d=r['verification_diagnostics'];row.update({f'LE{j+1}':v for j,v in enumerate(d['les'])});row.update({f'band{j+1}':v for j,v in enumerate(d['error_band'])})
            a=load_npz(ROOT/f'diagnostics/coupling_slice/blocks/{r["block_id"]}/attempts/{r["sample_id"]}/sample.npz');xx=a['X_long'][:,0];ii=find_peaks(xx,prominence=.1*np.std(xx),distance=2)[0];peaks.extend(dict(k=r['coupling_k'],x1=float(xx[q])) for q in ii)
        curve.append(row)
    frame=pd.DataFrame(curve).sort_values('k');frame.to_csv(OUT/'verified_coupling_slice.csv',index=False);pd.DataFrame(peaks).to_csv(OUT/'coupling_local_maxima.csv',index=False)
    fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained',sharex=True)
    for j,color in enumerate(COLORS+['#388B6F']):axs[0].errorbar(frame.k,frame[f'LE{j+1}'],yerr=frame[f'band{j+1}'],fmt='o-',ms=3,lw=.7,color=color,label=f'LE{j+1}')
    bad=~frame.status.eq('accepted');axs[0].scatter(frame.loc[bad,'k'],np.full(bad.sum(),.002),marker='x',color='black',s=16,label='Unresolved');axs[0].axhline(.002,color='black',ls=':',lw=.7);axs[0].legend(ncol=5,fontsize=8);axs[0].set_ylabel('Finite-time Lyapunov exponent')
    if peaks:
        ff=pd.DataFrame(peaks);axs[1].scatter(ff.k,ff.x1,s=2,color=COLORS[0])
    axs[1].set_xlabel('Coupling k');axs[1].set_ylabel('Observed x1 local maxima')
    for ax in axs:ax.grid(alpha=.15)
    save(fig,'coupling_slice')

def lyapunov_timescales():
    """Relate finite observation spans to verified exponents, never as inputs."""
    OUT.mkdir(exist_ok=True);le=np.load(D/'lyapunov.npy');y=np.load(D/'y.npy');sp=load_npz(D/'split_indices.npz');rng=np.random.default_rng(p.SEED+902);rows=[]
    for role in ['train','validation','id_test','ood_coupling','ood_delta','ood_all']:
        for c in range(3):
            ix=sp[role][y[sp[role]]==c]
            if not len(ix):continue
            for length in [500,1500,3000]:
                span=(length-1)*.1
                for exponent in ([0] if c==1 else [0,1] if c==2 else []):
                    growth=span*le[ix,exponent]
                    rows.append(dict(role=role,class_name=NAMES[c],length=length,rows=len(ix),exponent=exponent+1,span_model_units=span,
                        median_LE=float(np.median(le[ix,exponent])),median_efolds=float(np.median(growth)),p10_efolds=float(np.quantile(growth,.1)),fraction_fewer_than_one_efold=float((growth<1).mean())))
    pd.DataFrame(rows).to_csv(OUT/'observation_lyapunov_timescales.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,role in zip(axs,['train','id_test','ood_all']):
        for c,color in enumerate(COLORS):
            ix=sp[role][y[sp[role]]==c]
            if len(ix)>1800:ix=rng.choice(ix,1800,replace=False)
            ax.scatter(le[ix,0],le[ix,1],s=6,alpha=.35,color=color,label=NAMES[c])
        ax.axhline(.002,color='black',lw=.8,ls=':');ax.axvline(.002,color='black',lw=.8,ls=':');ax.set_xlabel('Verified LE1 (model units⁻¹)');ax.set_ylabel('Verified LE2 (model units⁻¹)');ax.set_title(role);ax.grid(alpha=.15)
    axs[-1].legend(fontsize=8);save(fig,'verified_first_second_exponents')
    features=np.load(D/'features_by_length.npy');fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for column,(length,j) in enumerate([(500,0),(1500,1),(3000,2)]):
        for row,(feature,name) in enumerate([(1,'Observed std(x1)'),(16,'Observed spectral entropy(x1)')]):
            ax=axs[row,column]
            for c,color in [(1,COLORS[1]),(2,COLORS[2])]:
                ix=sp['validation'][y[sp['validation']]==c];values=features[ix,j,feature]
                ax.hist(values,bins=25,density=True,histtype='step',lw=1.5,color=color,label=NAMES[c])
            ax.set_title(f'{length} points');ax.set_xlabel(name);ax.set_ylabel('Validation density');ax.grid(alpha=.15)
    axs[0,-1].legend(fontsize=8);save(fig,'observed_chaos_hyperchaos_feature_overlap')
    atomic_json(OUT/'timescale_scope.json',dict(
        spectra='Verified long numerical spectra are used only as diagnostic metadata, never as classifier inputs.',
        efolds='Span times positive exponent describes an asymptotic growth timescale. It is not a finite-window estimator guarantee or a classifier accuracy bound.',
        feature_overlap='Observed validation distributions; entropy normalization and spectral resolution themselves depend on window length. No 3000-point statistic is treated as an exact asymptotic truth.'))

@torch.inference_mode()
def feature_importance():
    if not (ROOT/'selection_frozen.json').exists():raise RuntimeError('Freeze the validation study before final interpretation.')
    selected=json.loads((ROOT/'selection_frozen.json').read_text());length=selected['length'];folder=ROOT/f'fits/length_{length}_full';cfg=json.loads((folder/'seed_42/complete.json').read_text())['cfg'];d=l.load_data(cfg);l.setup();x,f,_=d.tensors['validation'];nets=[];prefix=[];original=[]
    for seed in p.LEARNING['seeds']:
        cp=torch.load(folder/f'seed_{seed}/best.pt',map_location='cpu',weights_only=True);net=models.build(cp['cfg']);net.load_state_dict(cp['model']);net.eval();captured=[];hook=net.head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()));original.append(l.predict(net,x,f));hook.remove();nets.append(net);prefix.append(torch.cat(captured)[:,:-32])
    mask=d.validation_y>0;binary=d.validation_y[mask]-1
    def metric(prob):return f1_score(d.validation_y,prob.argmax(1),labels=[0,1,2],average='macro',zero_division=0),roc_auc_score(binary,prob[mask,2]/np.maximum(prob[mask,1:].sum(1),1e-12))
    reference,reference_auc=metric(np.mean(original,axis=0));rng=np.random.default_rng(p.SEED+901);rows=[]
    for j,name in enumerate(ref.FEATURE_NAMES):
        for rep in range(5):
            shuffled=f.clone();shuffled[:,j]=f[torch.from_numpy(rng.permutation(len(f))),j];prob=np.mean([net.head(torch.cat([latent,net.feature_net(shuffled)],1)).softmax(1).numpy() for net,latent in zip(nets,prefix)],axis=0);score,auc=metric(prob)
            rows.append(dict(feature=name,repetition=rep,reference_macro_f1=reference,macro_f1_drop=reference-score,reference_chaotic_hyper_auc=reference_auc,chaotic_hyper_auc_drop=reference_auc-auc))
    data=pd.DataFrame(rows);data.to_csv(OUT/'full_model_feature_permutation.csv',index=False);summary=data.groupby('feature',sort=False).agg(macro_f1_drop_mean=('macro_f1_drop','mean'),macro_f1_drop_sd=('macro_f1_drop','std'),chaotic_hyper_auc_drop_mean=('chaotic_hyper_auc_drop','mean'),chaotic_hyper_auc_drop_sd=('chaotic_hyper_auc_drop','std')).reset_index();summary.to_csv(OUT/'feature_importance_summary.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,7),layout='constrained');order=summary.sort_values('macro_f1_drop_mean')
    for ax,col,sd,title,color in [(axs[0],'macro_f1_drop_mean','macro_f1_drop_sd','Full model: macro-F1 drop',COLORS[0]),(axs[1],'chaotic_hyper_auc_drop_mean','chaotic_hyper_auc_drop_sd','Full model: C/H AUC drop',COLORS[2])]:
        ax.barh(order.feature,order[col],xerr=order[sd],color=color,alpha=.8);ax.axvline(0,color='black',lw=.6);ax.set_title(title,fontsize=11);ax.tick_params(labelsize=8);ax.grid(axis='x',alpha=.2)
    save(fig,'full_model_18_feature_importance')
    trainf=d.tensors['train'][1].numpy();corr=np.corrcoef(trainf.T);fig,ax=plt.subplots(figsize=(10,9),layout='constrained');im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_xticks(range(18),ref.FEATURE_NAMES,rotation=90,fontsize=7);ax.set_yticks(range(18),ref.FEATURE_NAMES,fontsize=7);fig.colorbar(im,ax=ax,label='Training correlation');save(fig,'training_feature_correlations')
    tr=d.train_y>0;rf=RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=1);rf.fit(trainf[tr],d.train_y[tr]-1);vf=f.numpy()[mask];refauc=roc_auc_score(binary,rf.predict_proba(vf)[:,1]);rows=[]
    for j,name in enumerate(ref.FEATURE_NAMES):
        for rep in range(5):
            ff=vf.copy();ff[:,j]=ff[rng.permutation(len(ff)),j];rows.append(dict(feature=name,repetition=rep,validation_auc=refauc,auc_drop=refauc-roc_auc_score(binary,rf.predict_proba(ff)[:,1])))
    pd.DataFrame(rows).to_csv(OUT/'feature_only_chaotic_hyper_permutation.csv',index=False)
    atomic_json(OUT/'feature_importance_scope.json',dict(length=length,model='full three-branch control',validation_macro_f1=reference,validation_conditional_chaotic_hyper_auc=reference_auc,feature_only_validation_auc=refauc,repetitions=5,
        limitation='Predictive dependence, not causality. Correlated amplitude features are not fractal-dimension estimates; permutation SD is not independent-simulation uncertainty.'))
def main():
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);phase_geometry();physics_figures();lyapunov_timescales();feature_importance();atomic_json(OUT/'complete.json',dict(phase_and_feature_analyses_complete=True,no_test_tuning=True))
if __name__=='__main__':main()
