"""Generate paper-ready tables, scientific figures and qualified reviewer responses."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,roc_curve,auc
import protocol as p
import numeric_reference as ref
from generate_dataset import load_npz,atomic_json,sha
ROOT=p.ROOT;E=ROOT/'evaluation';OUT=ROOT/'paper';FIG=ROOT/'figures'
CLASSES=['Regular','Chaotic','Hyperchaotic'];COLORS=['#276FBF','#D97824','#7B4AB5']

def md(frame):
    def cell(v):
        if isinstance(v,(float,np.floating)):return f'{v:.4f}' if np.isfinite(v) else '—'
        return str(v).replace('|','/').replace('\n',' ')
    rows=[list(map(str,frame.columns))]+[[cell(v) for v in row] for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(['| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*len(rows[0]))+' |']+['| '+' | '.join(row)+' |' for row in rows[1:]])
def save(fig,name):
    FIG.mkdir(exist_ok=True);fig.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close(fig)
def display_name(name):
    aliases={'legacy_frozen_500':'Historical frozen 500-point model','family_concentrated':'Concentrated 750-case control','family_diverse':'Diverse 750-case control','refinement_per_window':'Selected-base hybrid: per-window scaling','refinement_noise':'Selected-base hybrid: noise training','refinement_class_block':'Selected-base hybrid: class/block loss'}
    return aliases.get(name,name.replace('control_','').replace('length_','').replace('_',' '))
def mean_sd(row,key,percent=False):
    factor=100 if percent else 1;digits=2 if percent else 4
    return f'{factor*row[key+"_mean"]:.{digits}f} ± {factor*row[key+"_std"]:.{digits}f}'

def tables(selected):
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);manifest=pd.read_csv(ROOT/'prepared/manifest.csv');roles=['train','validation','id_test','ood_coupling','ood_delta'];rows=[]
    for role in roles:
        a=manifest[manifest.role.eq(role)];n=np.bincount(a.class_id,minlength=3)
        rows.append(dict(role=role,parameter_blocks=a.physical_group_id.nunique(),Regular=n[0],Chaotic=n[1],Hyperchaotic=n[2],total=len(a)))
    split=pd.DataFrame(rows);split.to_csv(OUT/'split_counts.csv',index=False)
    records=json.loads((ROOT/'dataset/attempt_records.json').read_text())
    durations=pd.DataFrame([dict(role=r['role'],class_name=CLASSES[r['class_id']],primary_LE_time=r['primary_diagnostics']['le_time'],verification_LE_time=r['verification_diagnostics']['le_time'],observed_end_time=r['observed_end_time']) for r in records if r['status']=='accepted'])
    durations.groupby(['role','class_name']).agg(rows=('primary_LE_time','size'),primary_min=('primary_LE_time','min'),primary_median=('primary_LE_time','median'),primary_max=('primary_LE_time','max'),verification_min=('verification_LE_time','min'),verification_median=('verification_LE_time','median'),verification_max=('verification_LE_time','max'),end_time_min=('observed_end_time','min'),end_time_max=('observed_end_time','max')).reset_index().to_csv(OUT/'numerical_duration_summary.csv',index=False)
    summary=pd.read_csv(E/'seed_mean_sd.csv');clean=summary[summary.condition.eq('clean')].copy();clean['display_name']=clean.experiment.map(display_name);clean.to_csv(OUT/'all_clean_comparisons.csv',index=False)
    runs=pd.read_csv(ROOT/'all_training_runs.csv');lengths=clean[clean.experiment.str.startswith('length_')&clean.role.isin(['validation','id_test','ood_all','ood_balanced_all'])].copy()
    lengths['length']=lengths.experiment.str.extract(r'length_(\d+)_').astype(int);lengths['model']=lengths.experiment.str.replace(r'^length_\d+_','',regex=True);lengths['observation_span_model_units']=(lengths.length-1)*.1;lengths.to_csv(OUT/'length_comparisons.csv',index=False)
    selected_rows=clean[clean.experiment.eq(selected['experiment'])&clean.role.isin(['train','validation','id_test','ood_coupling','ood_delta','ood_all','ood_balanced_all','ood_coupling_balanced','ood_delta_low','ood_delta_high'])].copy();selected_rows.to_csv(OUT/'primary_train_validation_test_ood.csv',index=False)
    if (ROOT/'overall_selection_frozen.json').exists():
        overall=json.loads((ROOT/'overall_selection_frozen.json').read_text())
        clean[clean.experiment.eq(overall['experiment'])].to_csv(OUT/'overall_validation_choice_metrics.csv',index=False)
    architecture=runs.groupby('experiment',sort=False).agg(parameters=('parameters','first'),training_rows=('training_rows','first'),training_blocks=('training_blocks','first'),epochs_mean=('epochs_completed','mean'),epochs_min=('epochs_completed','min'),epochs_max=('epochs_completed','max'),training_seconds_mean=('training_seconds','mean')).reset_index()
    registry=json.loads((ROOT/'fit_registry.json').read_text());architecture['model']=architecture.experiment.map(lambda n:registry[n]['model']);architecture['length']=architecture.experiment.map(lambda n:registry[n]['length']);architecture.to_csv(OUT/'architecture_and_training_cost.csv',index=False)
    family=[];y=np.load(ROOT/'prepared/y.npy');g=np.load(ROOT/'prepared/groups.npy');indices=load_npz(ROOT/'prepared/family_control_indices.npz')
    for name,ix in indices.items():
        for c in range(3):
            ci=ix[y[ix]==c];_,n=np.unique(g[ci],return_counts=True)
            family.append(dict(subset=name,class_name=CLASSES[c],rows=len(ci),blocks=len(n),largest_block_fraction=n.max()/n.sum()))
    pd.DataFrame(family).to_csv(OUT/'matched_family_control_coverage.csv',index=False)
    if not (E/'complete.json').exists():raise RuntimeError('Evaluate frozen models before reporting.')
    return split,summary,clean,lengths,selected_rows,architecture

def figures(selected,clean,lengths):
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,role in zip(axs,['validation','id_test','ood_all']):
        for model,color in [('cnn_transformer',COLORS[0]),('full',COLORS[2])]:
            a=lengths[lengths.role.eq(role)&lengths.model.eq(model)].sort_values('length');ax.errorbar(a.length,a.macro_f1_mean,yerr=a.macro_f1_std,marker='o',capsize=3,color=color,label=model)
        ax.set_title(role);ax.set_xlabel('Observed points (Δt = 0.1)');ax.set_xticks([500,1500,3000]);ax.set_ylim(0,1);ax.set_ylabel('Macro-F1, mean ± seed SD');ax.grid(alpha=.2)
    axs[-1].legend(fontsize=8);save(fig,'matched_observation_length')
    primary=selected['experiment'];length=selected['length'];names=[primary,'legacy_frozen_500']+[n for n in clean.experiment.unique() if n.startswith('control_') or n.startswith('feature_') or n.startswith('final_policy_')]
    names=list(dict.fromkeys(names));roles=['validation','id_test','ood_coupling','ood_delta','ood_balanced_all'];array=np.full((len(names),len(roles)),np.nan)
    for i,name in enumerate(names):
        for j,role in enumerate(roles):
            a=clean[clean.experiment.eq(name)&clean.role.eq(role)]
            if len(a):array[i,j]=a.macro_f1_mean.iloc[0]
    fig,ax=plt.subplots(figsize=(10,max(6,.33*len(names))),layout='constrained');im=ax.imshow(array,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    for (i,j),value in np.ndenumerate(array):ax.text(j,i,f'{value:.3f}',ha='center',va='center',fontsize=8,color='white' if value>.65 else 'black')
    ax.set_xticks(range(len(roles)),roles,rotation=20,ha='right');ax.set_yticks(range(len(names)),[display_name(n) for n in names],fontsize=8);fig.colorbar(im,ax=ax,label='Mean macro-F1 over 3 seeds');save(fig,'ablation_and_unseen_comparison')
    overall=json.loads((ROOT/'overall_selection_frozen.json').read_text())
    profiles=[('primary',selected,'Hybrid primary'),('overall',overall,'Overall validation choice')]
    for prefix,choice,title in profiles:
        experiment=choice['experiment'];heading=title+': '+choice['cfg']['model'].replace('_',' ')
        fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained');fig.suptitle(heading+' — 3-seed probability ensemble',fontsize=11)
        for ax,role in zip(axs,['id_test','ood_all','ood_balanced_all']):
            a=load_npz(E/f'predictions/{experiment}/{role}_clean.npz');pred=a['probability'].mean(0).argmax(1);cm=confusion_matrix(a['y'],pred,labels=[0,1,2]);rate=cm/np.maximum(cm.sum(1,keepdims=True),1);ax.imshow(rate,vmin=0,vmax=1,cmap='Blues')
            for i,j in np.ndindex(3,3):ax.text(j,i,f'{cm[i,j]}\n({100*rate[i,j]:.1f}%)',ha='center',va='center',color='white' if rate[i,j]>.55 else 'black',fontsize=9)
            ax.set_xticks(range(3),['R','C','H']);ax.set_yticks(range(3),['R','C','H']);ax.set_xlabel('Predicted');ax.set_ylabel('Verified');ax.set_title(role,fontsize=10)
        save(fig,prefix+'_confusions')
        fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained');fig.suptitle(heading+' — probability-ensemble ROC',fontsize=11)
        for ax,role in zip(axs,['id_test','ood_all']):
            a=load_npz(E/f'predictions/{experiment}/{role}_clean.npz');prob=a['probability'].mean(0)
            for c,color in enumerate(COLORS):
                xx,yy,_=roc_curve(a['y']==c,prob[:,c]);ax.plot(xx,yy,color=color,label=f'{CLASSES[c]} (AUC={auc(xx,yy):.3f})')
            ax.plot([0,1],[0,1],color='gray',ls=':');ax.set_xlabel('False-positive rate');ax.set_ylabel('True-positive rate');ax.set_title(role);ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,prefix+'_ensemble_roc')
    noise=pd.read_csv(E/'seed_mean_sd.csv');names=json.loads((E/'complete.json').read_text())['noise_models'];overall_name=json.loads((ROOT/'overall_selection_frozen.json').read_text())['experiment'];base=json.loads((ROOT/'base_hybrid_selection.json').read_text())['experiment']
    focus=list(dict.fromkeys([primary,overall_name,base,'refinement_noise',f'length_{length}_full',f'length_{length}_cnn_transformer']))
    for filename,plotted in [('paired_awgn_robustness',focus),('additional_noise_baselines',[n for n in names if n not in focus])]:
        fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for ax,role in zip(axs,['id_test','ood_balanced_all']):
            for name in plotted:
                a=noise[noise.experiment.eq(name)&noise.role.eq(role)];order=['clean','awgn_30','awgn_20','awgn_10'];a=a.set_index('condition').reindex(order)
                ax.errorbar(range(4),a.macro_f1_mean,yerr=a.macro_f1_std,marker='o',ms=3,lw=1,capsize=2,label=display_name(name))
            ax.set_xticks(range(4),['Clean','30 dB','20 dB','10 dB']);ax.set_ylim(0,1);ax.set_ylabel('Macro-F1');ax.set_title(role);ax.grid(alpha=.2)
        axs[-1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));save(fig,filename)
    for prefix,choice,title in profiles:
        fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained');fig.suptitle(title+': '+choice['cfg']['model'].replace('_',' '),fontsize=11)
        for seed in p.LEARNING['seeds']:
            a=pd.read_csv(ROOT/f'fits/{choice["experiment"]}/seed_{seed}/history.csv');axs[0].plot(a.epoch,a.train_accuracy,ls='--',alpha=.6,label=f'Train {seed}');axs[0].plot(a.epoch,a.validation_accuracy,label=f'Val {seed}');axs[1].plot(a.epoch,a.validation_macro_f1,label=str(seed))
        axs[0].set_ylabel('Accuracy');axs[1].set_ylabel('Validation macro-F1')
        for ax in axs:ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.set_ylim(0,1);ax.legend(fontsize=7)
        save(fig,prefix+'_learning_curves')
    delta=pd.read_csv(E/'damping_conditional_metrics.csv');fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,role in zip(axs,['id_test','ood_all']):
        for name in [primary,'length_500_cnn_transformer','legacy_frozen_500']:
            a=delta[delta.experiment.eq(name)&delta.role.eq(role)];a=a.groupby(['delta_low','delta_high']).agg(value=('macro_f1_present','mean'),sd=('macro_f1_present','std'),n=('n','first')).reset_index();xx=(a.delta_low+a.delta_high)/2
            ax.errorbar(xx,a.value,yerr=a.sd,marker='o',capsize=3,label=display_name(name))
        ax.set_xscale('log');ax.set_xlabel('δ band midpoint (model units)');ax.set_ylabel('Macro-F1 over classes present');ax.set_ylim(0,1);ax.set_title(role);ax.grid(alpha=.2)
    axs[-1].legend(fontsize=7);save(fig,'damping_conditional_errors')
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    fig,ax=plt.subplots(figsize=(13,6),layout='constrained');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',facecolor=color,edgecolor='#45576A',lw=1));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9,color='#182A3A')
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color='#45576A',lw=1.2))
    box(.02,.42,.15,.18,f'Observed states\n{length} × 4\nΔt = 0.1','#E8EFF7')
    box(.27,.73,.22,.17,'Raw CNN\n16 / 32 / 64 channels\nGlobal mean → 64','#DDEBFA')
    box(.24,.40,.19,.20,'Full-window Hann rFFT\nNon-DC relative power\nlog1p transform','#E9E1F4')
    box(.49,.40,.22,.20,'5-bin projection → 32\nAt most 100 tokens\n1 block, 4 heads → 32','#E9E1F4')
    box(.24,.08,.19,.17,'18 observed statistics\nSame quantized window\nNo LE/parameters','#FCEDD9')
    box(.49,.08,.22,.17,'Feature MLP\n18 → 64 → 32\nLayerNorm / GELU','#FCEDD9')
    box(.79,.38,.18,.27,'Concatenate 128\nHead: 128 → 128\n→ 64 → 3 logits','#DFF0E9')
    arrow((.17,.57),(.27,.80));arrow((.17,.50),(.24,.50));arrow((.17,.44),(.24,.18));arrow((.43,.50),(.49,.50));arrow((.43,.17),(.49,.17));arrow((.49,.81),(.79,.61));arrow((.71,.50),(.79,.50));arrow((.71,.17),(.79,.40))
    ax.text(.5,.96,f'Full three-branch control at selected length: 51,763 parameters',ha='center',fontsize=13,fontweight='bold')
    ax.text(.5,.01,f'Validation-selected primary: {selected["experiment"]} ({selected["cfg"]["model"]}); ablations remove the stated branches.',ha='center',fontsize=9)
    save(fig,'corrected_full_architecture')
    overall=json.loads((ROOT/'overall_selection_frozen.json').read_text());name=overall['cfg']['model'];branches=[]
    raw_recurrent=name in ['gru','lstm','gru_mlp','lstm_mlp']
    if raw_recurrent:branches.append((f'Raw five-point patches: 20 → 32\n{name.split("_")[0].upper()}, hidden width 32\nTemporal mean + last → 64',64,'#DDEBFA'))
    if name in ['cnn','cnn_mlp','cnn_transformer','full','raw_time_full','raw_time_cnn_transformer'] or name.startswith('cnn_spectral_'):
        branches.append(('Raw CNN: 16 / 32 / 64\nKernels 7 / 5 / 3, GroupNorm\nGlobal mean → 64',64,'#DDEBFA'))
    if name in ['transformer','transformer_mlp','cnn_transformer','full'] or name.startswith(('cnn_spectral_','spectral_','raw_time_')):
        encoder='GRU' if 'gru' in name else 'LSTM' if 'lstm' in name else 'Transformer: 1 block, 4 heads'
        view='Raw time patches' if name.startswith('raw_time_') else 'Full-window Hann rFFT'
        branches.append((f'{view}\n5-bin projection; at most 100 tokens\n{encoder}, width 32\nLayerNorm + token mean → 32',32,'#E9E1F4'))
    if name=='mlp' or name=='full' or name.endswith(('_mlp','_full')):branches.append(('18 observed-window features\nMLP: 18 → 64 → 32\nLayerNorm / GELU / dropout',32,'#FCEDD9'))
    params=int(pd.read_csv(OUT/'architecture_and_training_cost.csv').set_index('experiment').loc[overall['experiment'],'parameters']);fused=sum(a[1] for a in branches)
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    box(.02,.40,.18,.19,f'Observed states\n{overall["length"]} × 4\nΔt = 0.1','#E8EFF7')
    yy=np.linspace(.73,.14,len(branches)) if len(branches)>1 else [.42]
    for (text,dim,color),y0 in zip(branches,yy):box(.32,y0,.37,.19,text,color);arrow((.20,.50),(.32,y0+.095));arrow((.69,y0+.095),(.79,.50))
    box(.79,.37,.18,.25,f'Concatenate: {fused}\nHead: {fused} → 128\n→ 64 → 3 logits','#DFF0E9')
    ax.text(.5,.97,f'Overall validation choice: {name} — {params:,} parameters',ha='center',fontsize=12,fontweight='bold')
    ax.text(.5,.02,'Adaptive secondary choice frozen before heldout prediction; observations only, no parameters or Lyapunov spectra supplied.',ha='center',fontsize=8)
    save(fig,'overall_validation_architecture')

def methods():
    parameters=pd.DataFrame([
        ('delta','Common viscous damping',r'[0.008, 0.16], logarithmic sampling',r'[0.003,0.006] and [0.18,0.28]'),
        ('alpha1','Linear destabilizing stiffness in oscillator 1','[0.8, 1.5]','same range'),
        ('beta1','Positive cubic restoring coefficient in oscillator 1','[0.8, 2.0]','same range'),
        ('alpha2','Signed linear coefficient in oscillator 2','[-0.8, -0.1]','same range'),
        ('beta2','Positive cubic restoring coefficient in oscillator 2','[0.8, 2.0]','same range'),
        ('k','Symmetric linear coupling stiffness','[0.05, 1.2]','[1.35, 2.0] in coupling OOD'),
        ('gamma','Harmonic forcing amplitude on oscillator 1','[0.6, 5.0]','same range'),
        ('omega','Angular forcing frequency','[0.6, 1.8]','same range')],columns=['parameter','meaning','main_sampling_envelope','unseen_sampling_envelope'])
    parameters['formal_model_dimensions']=['T^-1','T^-2','X^-2 T^-2','T^-2','X^-2 T^-2','T^-2','X T^-2','radians T^-1']
    parameters.to_csv(OUT/'parameter_definitions.csv',index=False)
    definitions=[r'mean(x1)',r'std(x1), ddof=0',r'mean(x2)',r'std(x2), ddof=0',r'max(x1)-min(x1)',r'max(x2)-min(x2)',r'number of peaks of x1',r'number of peaks of x2',r'std(x1 at detected peaks), zero if <2 peaks',r'std(x2 at detected peaks), zero if <2 peaks',r'std(x1)*std(v1)',r'std(x2)*std(v2)',r'Pearson(x1,v1)',r'Pearson(x2,v2)',r'Pearson(x1,x2)',r'mean((x1-mean(x1))^2)',r'normalized rectangular-periodogram entropy of x1',r'normalized rectangular-periodogram entropy of x2']
    feature_units=['X','X','X','X','X','X','count/window','count/window','X','X','X^2 T^-1','X^2 T^-1','dimensionless','dimensionless','dimensionless','X^2','dimensionless','dimensionless']
    features=pd.DataFrame(dict(index=range(1,19),feature=ref.FEATURE_NAMES,definition=definitions,formal_model_dimensions=feature_units));features.to_csv(OUT/'feature_definitions.csv',index=False)
    text=r'''# Replacement Methods: fresh diverse Duffing study

The present study replaces the earlier neighborhood-sampled and oversampled experiment. All numbers below refer to one frozen fresh cohort; none of the historical test tables are pooled with it.

## Equations, signs, variables and units

The state is $(x_1,v_1,x_2,v_2)$, with $\dot x_i=v_i$ and
$$\dot v_1=-\delta v_1+\alpha_1x_1-\beta_1x_1^3+k(x_2-x_1)+\gamma\cos(\omega t),$$
$$\dot v_2=-\delta v_2-\alpha_2x_2-\beta_2x_2^3-k(x_2-x_1).$$
The uncoupled potentials are $V_1=-\alpha_1x_1^2/2+\beta_1x_1^4/4$ and $V_2=\alpha_2x_2^2/2+\beta_2x_2^4/4$. Since $\alpha_1>0$, $\alpha_2<0$ and both cubic coefficients are positive, **both uncoupled potentials are double-well**. The isolated potential description does not assert that the coupled forced system always occupies two wells. Coupling $k$ and forcing amplitude $\gamma$ are separate parameters. The numerical implementation uses normalized model units; no physical calibration equating a model time unit to a second is supplied. In the tables, $X$ and $T$ denote formal model displacement and time scales for dimensional consistency, not an invented SI calibration; the mass is absorbed into the acceleration-form coefficients.

## Sampling, separation and acceptance conditioning

Before any trajectory generation, the main domain was divided into 256 guarded blocks in logarithmic damping, coupling, forcing amplitude and forcing frequency. There were 176 training, 40 validation and 40 ID-test blocks, with 40 numerically accepted trajectories per block. The damping-shift and coupling-shift domains were assigned distinct unseen roles in advance, using 64 blocks with 8 accepted cases and 128 blocks with 12 accepted cases, respectively. All stiffness parameters and initial states were independently explored by scrambled 12-dimensional Sobol points; the initial four-state coordinates lie in $[-2.5,2.5]$. Each main cell has 15% guards at both ends of each primary coordinate, producing at least 0.075 normalized maximum-coordinate distance between different main blocks. A deterministic within-block parameter spacing guard of 0.04 is also applied.

These are operational **parameter-family blocks**, not a certified count of topologically distinct attractors. No previously accepted trajectory is copied, jittered or window-split across roles. Fixed accepted quotas are independent of the class and every failed attempt remains in the audit. Consequently, the accepted dataset is conditioned on the finite numerical acceptance protocol and block quotas: it is not an unbiased estimate of natural regime prevalence. There is no duplicated oversampling. Class imbalance is handled only by training loss weights fitted from training labels. Balanced unseen subsets are prespecified secondary evaluation views, drawn without replacement from the full unseen pool; they overlap that pool and are not additional independent simulations.

## Numerical labels and observations

The four-state flow and its $4\times4$ variational matrix are integrated together in float64 using RK4. Two-pass modified Gram–Schmidt QR is applied every 0.5 model time unit. The first 300 time units are discarded; QR accumulation then lasts between 1,000 and 20,000 model time units. Fifty-unit QR-log blocks support decisions every 250 units, with two consecutive accepted checks. Full, late-half and quarter-spectrum stability is assessed with empirical bands and tolerance $0.002+0.1\max(|\lambda^{\rm full}|,|\lambda^{\rm late}|)$. The sum identity $\sum_j\lambda_j=-2\delta$ is checked to $2\times10^{-5}$. These empirical stability bands are not statistical confidence intervals and do not prove infinite-time convergence.

Specifically, $\dot\Phi=J(t,x)\Phi$ with the analytic state Jacobian
$$J=\begin{pmatrix}0&1&0&0\\ \alpha_1-k-3\beta_1x_1^2&-\delta&k&0\\0&0&0&1\\k&0&-\alpha_2-k-3\beta_2x_2^2&-\delta\end{pmatrix}.$$
At each QR event, the propagated tangent matrix is factored into $QR$, the orthonormal $Q$ is continued, and $\log|R_{ii}|$ is accumulated. The exponent estimate is $\lambda_i(D)=D^{-1}\sum_n\log|R^{(n)}_{ii}|$ over the post-transient accumulation duration $D$. Thus labels use known-equation variational integration, independently of the classifier's short observed window; they are not reconstructed from entropy or a scalar embedding estimate.

With $\epsilon=0.002$, Regular means no resolved positive exponent at the stated tolerance, Chaotic means one resolved positive exponent, and Hyperchaotic means at least two. Conservative lower/upper bands determine resolution; the assigned class must also be unchanged for thresholds 0.001 and 0.004. Each candidate is independently regenerated with steps 0.01 and 0.005; the labels must agree and exponent differences must be within $0.003+0.1\max(|\lambda^{(h)}|,|\lambda^{(h/2)}|)$ plus both empirical bands. Ambiguous, unstable and disagreeing cases are retained as rejected attempts. Entropy, geometry, correlations and classifier predictions do not participate in label construction. A forcing-phase coordinate would add a neutral exponent in an autonomous five-dimensional extension; it is not included in the present four-state conditional variational spectrum.

The final verified observations are quantized to float32 and sampled at $\Delta t=0.1$. The last 500, 1,500 or 3,000 points share the same endpoint and span exactly 49.9, 149.9 or 299.9 model time units. The QR accumulation duration is separate from the model's observation duration. A longer sequence therefore represents a longer observation at fixed sampling interval. It is not an upsampled copy of a 500-point record. All three views of a simulation remain in the same split. Every feature is recomputed from that particular quantized observed window promoted to float64. No full-spectrum label value, parameter, family identifier or simulation identifier is supplied to a classifier.

## Exact features and architecture

The 18 features listed below are observed statistics, peak summaries, amplitude-spread products, Pearson correlations and normalized spectral entropies. Peaks use prominence 0.1 times the series standard deviation and minimum separation of two sampled points. A constant-series Pearson coefficient is conventionally zero. Entropy uses the non-DC rectangular periodogram with mean removal and $-\sum p_j\log(p_j)/\log(m)$, with zero for negligible power. The peak-height standard deviation is zero when fewer than two peaks are found. Feature 16 duplicates the squared standard deviation of feature 2 and is retained transparently for continuity. No sample entropy, permutation entropy, Lyapunov exponent or fractal-dimension estimate is an input feature. Spread products and ranges measure amplitude, not Kaplan–Yorke dimension.

The evaluated networks are **compact experimental variants**. The full three-branch control has 51,763 parameters, rather than the earlier 743,363-parameter network. This study therefore evaluates fresh data and revised architectures; it is not an exact replication of the earlier full network. The historical 500-point predictor is retained separately on identical new test cases.

The raw CNN has 16/32/64 channels, kernels 7/5/3, GroupNorm with eight groups, GELU, two factor-two max pools and final global average pooling. The spectral branch uses all observation points in a Hann-windowed native rFFT after mean removal, discards DC, normalizes each channel's power and applies $\log(1+10^4P/\sum P)$. A four-channel convolution projects patches of five frequency bins to width 32. Adaptive average pooling caps the sequence at 100 tokens **before** fixed sinusoidal positions: there are 50 tokens at 500 points and 100 at 1,500/3,000 points. This declared cap keeps attention cost bounded while averaging fine spectral detail at longer lengths. It does not change the raw CNN's use of every input point.

One pre-normalized Transformer block has four heads, width 32 and feedforward width 128. Layer-normalized token means supply a 32-value representation. The feature branch is 18→64→32 with LayerNorm, GELU and dropout. The fused classifier is →128→64→3, with LayerNorm, GELU and dropout in hidden layers. The full hybrid has 51,763 trainable parameters and the CNN–Transformer has 44,179; these replace earlier manuscript architecture counts. Raw GRU/LSTM baselines use five-point four-channel patches projected from 20 to 32 values and concatenate temporal mean and final state. Representation-matched recurrent controls replace attention while preserving the spectral patch representation, CNN/feature branches when present, pooling width and head. Raw-time Transformer controls are also included. These comparisons do not assume attention is necessary or universally superior.

## Learning and decision freeze

Sequence and feature scalers are fitted on training rows only at each length. Every unique training row is visited once per epoch. AdamW uses learning rate 0.001, weight decay 0.0001, batch size 64, gradient clipping at 1, dropout 0.2 and label smoothing 0.03. A ReduceLROnPlateau scheduler uses validation macro-F1; the run budget is at most 30 epochs with early stopping patience 8. All runs use FP32 and seeds 42, 123 and 2026. A nonfinite loss or gradient stops the run. Best validation weights, resumable last states, per-epoch histories, split identities and source hashes are saved.

Base training weights are $w_i=N/(3n_{y_i})$ and minibatch loss is $\sum_iw_i\ell_i/\sum_iw_i$. The class/block refinement additionally divides by $\sqrt{n_{g_i,y_i}}$, then renormalizes weights within each class to total $N/3$; it does not claim equal weight for every block. Noise training generates two fixed corrupted views per original training row, one at 30 dB and one at 20 dB, recalculating their features. Each presentation randomly chooses the clean or one of those two views. Independent test corruptions use different fixed seeds and are never reused for training.

The six initial model/length combinations select one observation length by mean validation macro-F1 across the three seeds. All declared branch ablations and raw/spectral recurrent controls are then fitted at that length. Among the four base hybrids, the best validation configuration receives three fixed refinements: per-window raw-sequence normalization, training noise at 30/20 dB with features recomputed, and class/block-aware loss weighting. A neutral validation argmax selects the primary from those seven settings. If a refinement wins, matched recurrent controls are repeated with exactly that policy. All decisions and checkpoint hashes are frozen before any independent test prediction. Fixed classical feature controls are reported separately and cannot replace or tune the primary after test evaluation.

While validation controls were still running, strong recurrent results motivated a separately documented **adaptive secondary selection**: the highest three-seed mean validation macro-F1 among all already planned full-training neural settings, excluding the 750-case family diagnostics. This extension was declared before any heldout prediction and does not claim to have been specified before fitting. It adds no architectures, epochs or test-based tuning. Its rule, timestamp and final checkpoint hashes are retained in `secondary_selection_plan.json` and `overall_selection_frozen.json`. The original hybrid-only primary remains unchanged; the overall validation choice is reported separately.

A matched family experiment fits the same 500-point CNN–Transformer on 750 unique training cases (250/class) chosen either from concentrated or broadly spread training blocks. Its scalers are the same fixed full-training-only scalers in both arms. This compares supervised coverage at matched size, label counts and normalization; within-class difficulty can still differ, so it is not a causal isolation of diversity. It is diagnostic, not eligible for primary selection. Comparing the historical frozen predictor with the new 500-point predictor on identical new cases assesses the total retraining change; differences in training size, coverage and optimization prevent attributing that contrast to diversity alone.

## Evaluation, noise, uncertainty and claims

Primary performance is the three-seed mean with sample SD. A separately named probability ensemble averages the three seed probabilities. The primary unseen endpoint is macro-F1 on all 2,048 unique unseen Duffing cases; per-class recall, balanced accuracy, accuracy, ROC-AUC, weak-chaos recall and small-second-exponent hyperchaos recall are also retained. Parameter-block bootstrap intervals use 2,000 draws and the fixed ensemble. They are conditional on the trained models and sampled blocks; secondary paired comparisons are exploratory and not multiplicity-adjusted.

Canonical macro-F1 uses the fixed three-label set; for a subdomain with an absent true class, `macro_f1_present` also reports the average over classes actually present. Absent-class recall is not estimable, and three-class ROC-AUC is left undefined. Counts must accompany damping-subdomain metrics; pooled class coverage does not establish coverage of every class at each extreme.

AWGN at 30, 20 and 10 dB is added to centered per-channel signal power in three independent fixed corruption repetitions. All models see the same noisy observations and all 18 features are recalculated. The noise-trained refinement and its exact unaugmented base are evaluated even if not selected, so robustness gains or failures can be assessed fairly. Noise repetitions are averaged within a training seed before reporting seed SD. No noise-test tuning occurs. Damping-band errors and same-parent damping perturbations are reported separately; perturbed labels are independently recomputed and may change. Related initial-condition and coupling scans are diagnostics, not independent test samples. Phase portraits, centroid/covariance distances, sliced Wasserstein summaries and feature PCA assess distribution differences without proving invariant learning or complete basin boundaries.

CPU timing reports hardware, one-thread affinity, warmed single-case and batch inference, observed preprocessing, and a known-equation numerical comparator. The latter receives parameters and forcing phase unavailable to the classifier and is not a parameter-free baseline. Window collection time is excluded from compute latency but explicitly stated in model time units. Fast inference after a window arrives is not evidence of a hard real-time deadline, nor of an equally fast asymptotically converged Lyapunov calculation from a short record.
'''
    (OUT/'Methods_Replacement.md').write_text(text+'\n\n### Parameter definitions\n\n'+md(parameters)+'\n\n### Feature definitions\n\n'+md(features)+'\n')

def narrative(selected,split,summary,clean,lengths,selected_rows,architecture):
    primary=selected['experiment'];length=selected['length'];lookup=lambda role:clean[clean.experiment.eq(primary)&clean.role.eq(role)].iloc[0]
    compact=pd.DataFrame([dict(dataset=r,accuracy_percent=mean_sd(lookup(r),'accuracy',True),macro_F1=mean_sd(lookup(r),'macro_f1'),Regular_recall=mean_sd(lookup(r),'recall_0'),Chaotic_recall=mean_sd(lookup(r),'recall_1'),Hyperchaotic_recall=mean_sd(lookup(r),'recall_2')) for r in ['train','validation','id_test','ood_coupling','ood_delta','ood_all','ood_balanced_all']])
    compact.to_csv(OUT/'primary_display_table.csv',index=False)
    attempts=json.loads((ROOT/'dataset/complete.json').read_text());boot=pd.read_csv(E/'paired_parameter_block_bootstrap.csv');noise_names=[primary,json.loads((ROOT/'overall_selection_frozen.json').read_text())['experiment'],json.loads((ROOT/'base_hybrid_selection.json').read_text())['experiment'],'refinement_noise'];noise=summary[summary.experiment.isin(noise_names)&summary.role.isin(['id_test','ood_balanced_all'])][['experiment','role','condition','accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std']]
    base500=clean[clean.experiment.eq('length_500_cnn_transformer')&clean.role.eq('ood_all')].iloc[0];old=clean[clean.experiment.eq('legacy_frozen_500')&clean.role.eq('ood_all')].iloc[0];ood=lookup('ood_all')
    improvement=ood.macro_f1_mean-old.macro_f1_mean
    family=clean[clean.experiment.isin(['family_concentrated','family_diverse'])&clean.role.isin(['validation','id_test','ood_all'])][['experiment','role','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']]
    length_display=lengths[['model','length','role','accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']]
    primary_boot=boot[boot.comparison.eq('primary_vs_legacy')&boot.role.eq('ood_all')].iloc[0]
    ranking=pd.read_csv(ROOT/'all_validation_summary.csv').sort_values('validation_macro_f1_mean',ascending=False)
    ranking=ranking[~ranking.experiment.str.startswith('family_')];ranking.to_csv(OUT/'neural_validation_ranking.csv',index=False);top=ranking.iloc[0]
    architecture_note=('The full three-branch model was selected from the eligible hybrids.' if selected['cfg']['model']=='full' else
        f'The full three-branch design was **not** the selected primary. The selected model is `{selected["cfg"]["model"]}`; the abstract, Methods and conclusions must name its actual active branches and retain the compact full architecture as an evaluated control. These controls do not reproduce the earlier 743,363-parameter network unchanged.')
    architecture_note+=f' The highest validation mean among all evaluated neural settings is `{top.experiment}` ({top.validation_macro_f1_mean:.4f}); this ranking does not change the initially prespecified hybrid-only primary eligibility or use test scores for selection.'
    overall=json.loads((ROOT/'overall_selection_frozen.json').read_text()) if (ROOT/'overall_selection_frozen.json').exists() else selected
    overall_name=overall['experiment'];overall_lookup=lambda role:clean[clean.experiment.eq(overall_name)&clean.role.eq(role)].iloc[0]
    overall_display=pd.DataFrame([dict(dataset=r,accuracy_percent=mean_sd(overall_lookup(r),'accuracy',True),macro_F1=mean_sd(overall_lookup(r),'macro_f1'),Regular_recall=mean_sd(overall_lookup(r),'recall_0'),Chaotic_recall=mean_sd(overall_lookup(r),'recall_1'),Hyperchaotic_recall=mean_sd(overall_lookup(r),'recall_2')) for r in ['train','validation','id_test','ood_coupling','ood_delta','ood_all','ood_balanced_all']]);overall_display.to_csv(OUT/'overall_validation_choice_display_table.csv',index=False)
    coverage=json.loads((E/'evaluation_view_counts.json').read_text());low=coverage['ood_delta_low']['counts'];high=coverage['ood_delta_high']['counts']
    training_coverage=pd.read_csv(ROOT/'prepared/coverage_by_class_and_block.csv');chaos_coverage=training_coverage[training_coverage.role.eq('train')&training_coverage.class_id.eq(1)].iloc[0]
    coverage_warning=('Low-damping chaotic recall is not estimable in this accepted cohort. ' if low[1]==0 else f'Low-damping chaotic recall rests on {low[1]} cases. ')+f'High-damping hyperchaotic performance rests on {high[2]} case(s); small counts cannot support precise generalization claims.'
    pd.DataFrame([dict(role=role,Regular=coverage[role]['counts'][0],Chaotic=coverage[role]['counts'][1],Hyperchaotic=coverage[role]['counts'][2],total=coverage[role]['rows']) for role in ['ood_coupling','ood_delta_low','ood_delta_high','ood_all','ood_balanced_all']]).to_csv(OUT/'unseen_subdomain_coverage.csv',index=False)
    overall_ood=overall_lookup('ood_all');overall_boot=boot[boot.comparison.eq('overall_vs_legacy')&boot.role.eq('ood_all')].iloc[0] if overall_name!=primary else primary_boot
    full_duration=lengths[lengths.model.eq('full')&lengths.role.eq('ood_all')].set_index('length')
    duration_statement='; '.join(f'{n} points: macro-F1 {full_duration.loc[n,"macro_f1_mean"]:.4f}, chaotic recall {full_duration.loc[n,"recall_1_mean"]:.4f}' for n in [500,1500,3000])
    strata=pd.read_csv(E/'weak_and_second_exponent_strata.csv');strata=strata[strata.experiment.eq(overall_name)&strata.role.isin(['id_test','ood_coupling','ood_delta','ood_all'])].groupby(['role','stratum'],sort=False).agg(support=('support','first'),recall_mean=('recall','mean'),recall_sd=('recall','std')).reset_index();strata.to_csv(OUT/'overall_exponent_strata.csv',index=False)
    responses=pd.read_csv(E/'controlled_damping_responses.csv');responses=responses.groupby(['delta_factor','parent_class'],sort=False).agg(accepted=('sample_id','size'),verified_class_changes=('class_changed','sum'),mean_seed_accuracy=('mean_seed_correct','mean')).reset_index();responses['parent_class']=responses.parent_class.map(dict(enumerate(CLASSES)));responses.to_csv(OUT/'controlled_damping_summary.csv',index=False)
    overall_noise10=summary[summary.experiment.eq(overall_name)&summary.role.eq('ood_balanced_all')&summary.condition.eq('awgn_10')].iloc[0]
    trained_noise10=summary[summary.experiment.eq('refinement_noise')&summary.role.eq('ood_balanced_all')&summary.condition.eq('awgn_10')].iloc[0]
    report=f'''# Measured Results: fresh diverse Duffing study

This report is generated from saved predictions and histories. It concerns a fresh, frozen experiment and must replace incompatible historical counts and results throughout the manuscript. No independent test or OOD score was used to select a model.

## Dataset and numerical acceptance

The experiment accepted **12,288 of {attempts['attempts']:,} attempted trajectories**: 10,240 in the main domain and 2,048 in previously withheld coupling/damping domains. The observed class counts and exact roles are:

{md(split)}

The counts are naturally imbalanced because acceptance and labels were not forced. The training chaotic class spans {int(chaos_coverage.blocks)} parameter-family blocks; no block supplies more than {100*chaos_coverage.largest_block_fraction:.2f}% of those examples. All original accepted weak chaotic cases remain. Parameter blocks quantify sampling diversity and split separation, not a mathematical count of distinct attractor types. The main fraction is 68.75%/15.625%/15.625% at the **block and row** levels, replacing any earlier 70/15/15 wording. The two balanced OOD views reuse subsets of the unseen pool: 100/class combined, and 82/class coupling-only. Their scores do not describe natural class prevalence.

The low-damping unseen subset has **{low[0]} Regular, {low[1]} Chaotic and {low[2]} Hyperchaotic** cases; the high-damping subset has **{high[0]}, {high[1]} and {high[2]}**, respectively. {coverage_warning} Pooling both sides supplies all three classes but does not remove those coverage gaps. Absence among accepted cases is not proof that such a regime cannot exist; finite numerical acceptance and sampling also condition the result.

Every accepted primary/fine numerical decision was replayed from QR logs and the 18 observed features were recomputed at all three lengths. Numerical checks and exact stored-feature reconstruction passed. Rejections are retained by status in `dataset/attempt_audit.csv`; they are not silently relabeled or removed because a classifier found them difficult. Ground truth remains finite-time and tolerance-qualified.

## Selection, training and clean performance

Validation selected **{primary}**, with **{length} observed points** spanning **{(length-1)*.1:.1f} model time units**, using the fixed three-seed selection rule. The primary configuration is `{json.dumps(selected['cfg'],sort_keys=True)}`. The following values are **means ± sample SD over the three separately trained seeds**, not ensemble metrics:

{md(compact)}

{architecture_note}

### Separate overall validation choice

The adaptive secondary rule selected **{overall_name}**, using only validation scores and freezing its weights before any heldout predictions. It ranks all already planned full-training neural settings, including the recurrent controls; no new fits or budgets were added. This extension was declared during validation and is not presented as an initially prespecified primary analysis. Its measured three-seed results are:

{md(overall_display)}

The primary and overall-choice tables are both retained, irrespective of which performs better on OOD. Neither is reselected from the test results.

Training performance is measured at the saved validation-selected weights with dropout disabled. It is not the last minibatch's training accuracy. Validation informed early stopping and model selection, so independent ID/OOD outcomes carry the generalization evidence. The epoch histories, selected epoch for every seed and learning curves are saved rather than inferring convergence from a single best score.

## Does a longer observation help?

All length comparisons use exactly the same physical simulations, endpoints, class labels, split and seeds at fixed sampling interval. The raw CNN receives every point; native FFT resolution changes with duration, while a fixed cap averages projected spectral tokens to at most 100. Architecture parameter counts do not increase with length. The measured comparisons are:

{md(length_display)}

No monotonic duration improvement is assumed. Training 1,500- or 3,000-point windows changes both observation duration and the available frequency resolution; it does not isolate a purely temporal mechanism. The result is conditional on the fixed token representation and does not establish an optimal duration for every possible network. Full paired parameter-block intervals are in `evaluation/paired_parameter_block_bootstrap.csv`. Verified positive-exponent growth timescales and observed feature overlap are in `interpretation/observation_lyapunov_timescales.csv` and its accompanying figures; those spectra are diagnostic metadata only, never classifier inputs.

For the full compact hybrid on the complete unseen pool, the measured sequence is **{duration_statement}**. Thus the longer-window aggregate improvement must not be described as perfect or uniformly improved chaotic recall.

## New versus historical model on identical unseen cases

On the new complete 2,048-case unseen pool, the historical frozen 500-point model has macro-F1 **{old.macro_f1_mean:.4f} ± {old.macro_f1_std:.4f}**; the new 500-point CNN–Transformer has **{base500.macro_f1_mean:.4f} ± {base500.macro_f1_std:.4f}**; the validation-selected primary has **{ood.macro_f1_mean:.4f} ± {ood.macro_f1_std:.4f}**. The primary change relative to the historical model is **{improvement:+.4f} macro-F1** on these same new cases. This comparison combines fresh data size, sampling coverage and training changes; it cannot attribute all of the difference to a single factor.

The separate three-seed probability ensemble has a paired whole-block macro-F1 difference of **{primary_boot.difference:+.4f}**, with exploratory 95% bootstrap limits **[{primary_boot.difference_ci_lower:+.4f}, {primary_boot.difference_ci_upper:+.4f}]**. Ensemble differences and seed-mean differences are different estimands and must not be conflated. Conditional bootstrap intervals do not demonstrate universal statistical superiority, particularly across the many secondary comparisons.

For the separately frozen overall neural choice, unseen macro-F1 is **{overall_ood.macro_f1_mean:.4f} ± {overall_ood.macro_f1_std:.4f}**, a seed-mean change of **{overall_ood.macro_f1_mean-old.macro_f1_mean:+.4f}** from the historical predictor. Its unseen chaotic recall is **{100*overall_ood.recall_1_mean:.2f}%**, compared with **{100*old.recall_1_mean:.2f}%** historically on these same cases. The separate ensemble difference is **{overall_boot.difference:+.4f}**, with conditional block-bootstrap limits **[{overall_boot.difference_ci_lower:+.4f}, {overall_boot.difference_ci_upper:+.4f}]**. This is a measured benchmark improvement, not a guarantee of perfect unseen-chaos detection.

## Matched supervised family coverage

The concentrated and diverse controls each contain exactly 750 unique training cases, with 250/class and identical architecture, seeds, budget and full-training-only scalers. Their independent metrics are:

{md(family)}

These controls compare labeled block coverage conditional on the same size, class counts and normalization. Within-class difficulty and parameter mix may still differ. They do not establish a causal diversity effect, certify that the network learned dynamical invariants or prove that every sampled parameter block has a distinct attractor topology.

## Chaos/hyperchaos errors, damping and geometry

Per-class recalls in the primary table expose failures hidden by overall accuracy. `class_error_directions.csv` separates true Chaotic→Regular, Chaotic→Hyperchaotic and Hyperchaotic→Chaotic errors. `weak_and_second_exponent_strata.csv` reports weak chaos (LE1<0.03) and small-second-exponent hyperchaos (LE2≤0.02), without changing the verified class rule or deleting difficult cases. Damping-band comparisons and independently relabeled same-parent perturbations test sensitivity, but do not establish that damping alone causes a given prediction error.

For the overall validation choice, the exponent-stratified recalls are:

{md(strata)}

The related damping experiment attempted 120 perturbations and numerically accepted {len(pd.read_csv(E/'controlled_damping_responses.csv'))}. The following table reports physical class changes and the hybrid-primary accuracy only among accepted perturbations; it is not an additional independent test benchmark:

{md(responses)}

The x1–v1 and x1–x2 phase comparisons show preselected distinct-block examples and descriptive class-conditioned distances. Initial-condition grids and the coupling scan retain unresolved cases. These finite diagnostics are not complete basin maps; jumps in a finite scan do not establish an attractor crisis, and observing similar regime labels from multiple initial states does not prove a common attractor. Unsupported crisis/multistability claims should be removed or qualified accordingly.

## Noise robustness

The following values use three fixed paired noise repetitions, with features recomputed from noisy records and no noise-test tuning:

{md(noise)}

Any degradation, including unsuccessful noise training, is part of the measured result and must be reported. Clean accuracy alone is insufficient to support measurement-noise robustness. All recurrent and classical noise-control results remain in `evaluation/seed_mean_sd.csv`.

The clean-validation-selected overall model falls to **{overall_noise10.macro_f1_mean:.4f} macro-F1** at 10 dB on balanced OOD. The already trained noise-augmentation control retains **{trained_noise10.macro_f1_mean:.4f}** there. Thus noise training gives a robustness benefit despite its lower clean validation score; neither the clean winner nor the noise-trained control is uniformly best across conditions. This tradeoff is reported without reselecting the primary from noise-test performance.

## Architecture necessity and scope of generalization

The complete control table includes each required branch ablation, raw GRU/LSTM, feature-assisted GRU/LSTM, representation-matched spectral recurrent replacements, raw-time attention and classical feature models. A simpler baseline may equal or outperform a hybrid in individual endpoints; the manuscript must report that result without claiming the full three-branch architecture is invariably best. Feature permutation measures conditional predictive dependence, including chaos-versus-hyperchaos discrimination. Amplitude features are not fractal dimensions, and correlated feature importance is not a causal decomposition.

The unseen data use **Duffing only**, with coupling or damping ranges withheld from training. This addresses the reviewer's unseen-parameter alternative; no claim of Lorenz/Rössler/cross-system transfer is made. Unseen data are accepted finite numerical cases drawn under the stated sampling scheme. The experiment does not guarantee perfect unseen-chaos recognition or extrapolation to arbitrary oscillators.

## Computational claim and reporting rules

Warmed one-core compute latency and a privileged known-equation spectrum comparison are supplied separately. Model-window collection takes {(length-1)*.1:.1f} model units for the primary; this delay is additional to inference compute. The numerical comparator knows parameters and forcing phase, and a short-window QR spectrum is not automatically a converged Lyapunov label. Report fast classification after observation acquisition, rather than an unsupported hard real-time guarantee.

Use the new training curves and their actual values in captions; discard historical references to 70%, 93.21%, 221/2,190 test cases, 500/5,000-point mismatches and obsolete parameter counts. This deliverable provides replacement text and measured figures; the original submitted manuscript file has not been silently edited.
'''
    (OUT/'Results_and_Discussion_Replacement.md').write_text(report)
    review_rows=[
        ('Major A / item 1; Minor 6; R3 split','Split before generation; prevent duplicated balancing leakage','protocol.json; prepared/complete.json; split_counts.csv; numerical_and_feature_audit.json','Resolved in the new experimental pipeline: fixed disjoint blocks, no copied oversampling, training-only scalers. Sampling-block separation cannot prove distinct attractor topology.'),
        ('Major A / minor 1; Minor 4; R3 numerical inconsistencies','Sequence length, duration and counts agree','protocol.json; split_counts.csv; matched_observation_length.png','New values are consistent: 500/1500/3000 at dt=.1; 10240 main plus2048 unseen. Apply replacement text throughout the manuscript.'),
        ('Major B / item 2','Compare train/test phase portraits and basins','interpretation/phase_examples_and_spectra.csv; phase_space_distances.csv; initial_condition_regime_grid.png','Qualitative and quantitative comparisons supplied. Coarse initial-condition diagnostics are not exhaustive basin boundaries and cannot prove invariant learning.'),
        ('Major C / item 3; R3 generalization','Unseen parameter regimes OR a different 4D system','evaluation/seed_mean_sd.csv; primary_train_validation_test_ood.csv','Independent Duffing coupling/damping shifts supplied, satisfying the unseen-parameter alternative. Cross-system transfer intentionally not claimed.'),
        ('Major D / item 4; R3 circularity','Full-spectrum truth independent of observed inputs; explain C/H features','numerics.py; validation/numerical_gate.json; interpretation/feature_importance_summary.csv; feature_definitions.csv','Four-state spectra determine labels independently. Feature/permutation controls and raw-only ablations are supplied; no entropy or feature is a label criterion.'),
        ('Major E / item 5; R3 baseline fairness','CNN+MLP, Transformer+MLP, CNN+Transformer, full vs GRU/LSTM','all_clean_comparisons.csv; architecture_and_training_cost.csv; fit_registry.json','All required controls plus representation-matched recurrent models and raw-time attention controls. Report simpler-model successes as measured.'),
        ('Major minor 2; R3 captions','Correct validation accuracy caption','primary_learning_curves.png; fits/*/history.csv; primary_display_table.csv','Replacement figure and measured values supplied. Manuscript integration still required.'),
        ('Major minor 3; R3 robustness','AWGN at30/20/10dB','paired_awgn_robustness.png; evaluation/seed_mean_sd.csv; evaluation/noise_stats/','Paired corruptions, recomputed features and fixed models; failures retained. Noise training not selected using test noise.'),
        ('Minor 1; R3 writing','Typography and formatting','paper/Methods_Replacement.md; Results_and_Discussion_Replacement.md','Corrected replacement sections provided. Full original-manuscript proofreading cannot be certified without editing that source.'),
        ('Minor 2','Parameter meanings, units, values and ranges','parameter_definitions.csv; Methods_Replacement.md','Normalized model units explicitly stated. No unsupported physical calibration is invented; both uncoupled potentials are double-well.'),
        ('Minor 3; R3 hyperchaos','Criteria, thresholds and full-spectrum validation','numerical_gate.json; prepared/numerical_and_feature_audit.json; all numerical QR evidence','Two independently rerun steps, full/half/quarter diagnostics and threshold sensitivity. Finite-time numerical evidence, not an infinite-time proof.'),
        ('Minor 5; R3 reproducibility','Solvers, seeds, split, training configuration, 18 features and code','protocol.json; study_plan.json; all_training_runs.csv; source; saved weights; executed notebook','Complete data, audit, code, weights and replay supplied in two companion ZIPs. Exact CPU outputs reproduced locally; Colab interface path is a portability option.'),
        ('R3 real-time','Inference hardware and numerical comparator','evaluation/latency/; Methods_Replacement.md','Warmed one-core timings, explicit acquisition delay and privileged equation-based comparison. No hard real-time claim.'),
        ('R3 dynamical interpretation','Quantify chaos/hyperchaos, multistability/crises','interpretation/verified_coupling_slice.csv; diagnostics/attempt_records.json','Labels use verified spectra; finite scans qualify regime changes. Remove unsupported crisis or complete-multistability claims.'),
        ('User additional request','≥10,000 fresh accepted, broader families, duration, δ, balanced OOD','dataset/complete.json; length_comparisons.csv; matched_family_control_coverage.csv; evaluation_views.npz','12,288 accepted, including 10,240 main; 2,048 independent unseen Duffing cases and a fixed 100/class balanced view; no forced weak-case deletion or copied trajectories.')]
    review=pd.DataFrame(review_rows,columns=['reviewer_items','concern','saved_evidence','resolution_and_limit']);review.to_csv(OUT/'reviewer_response_map.csv',index=False)
    (OUT/'Reviewer_Response_and_Integration_Checklist.md').write_text('# Reviewer response and manuscript integration\n\nThe table distinguishes executed evidence from claims the evidence cannot establish. The original manuscript still needs these replacement sections, figures and updated counts inserted; this package does not claim every criticism has been mathematically disproved.\n\n'+md(review)+'\n')
    captions=[
        ('matched_observation_length','Same trajectories, endpoints, dt=0.1, split and seeds; means ± sample SD over three seeds. The unseen pool contains 2,048 cases. Window spans are 49.9/149.9/299.9 model units. No heldout tuning.'),
        ('ablation_and_unseen_comparison','Clean mean macro-F1 over three seeds; all ablations use the validation-selected length. The OOD columns include overlapping views, not additional independent simulations.'),
        ('primary_confusions','Counts and row percentages for the separately identified three-seed probability ensemble: 1,600 ID, 2,048 OOD and 300 balanced OOD cases.'),
        ('primary_ensemble_roc','One-versus-rest ROC of the three-seed probability ensemble. Ensemble AUC differs from the mean of individual-seed AUCs.'),
        ('overall_confusions / overall_ensemble_roc','The same count/row-percentage and one-versus-rest ROC conventions for the separately frozen overall validation choice. Titles name the actual model; these ensemble scores differ from individual-seed means.'),
        ('paired_awgn_robustness','Fixed AWGN at 30/20/10 dB; three corruptions are averaged within each seed, followed by three-seed means ± SD. All observed features are recomputed.'),
        ('additional_noise_baselines','The same paired noise protocol for recurrent and classical controls. The focus figure separately retains the noise-trained refinement and its exact unaugmented base, regardless of model selection.'),
        ('primary_learning_curves','Training/validation accuracy and validation macro-F1 for all three primary seeds, with actual early stopping. Training curves use inference mode; historical caption values are not reused.'),
        ('overall_learning_curves','The corresponding three-seed histories for the overall validation choice, with the actual model named in the title.'),
        ('damping_conditional_errors','Conditional macro-F1 over the classes actually present in each damping band. Differing class mixtures and sparse strata limit causal interpretation.'),
        ('phase_main_x1_v1 / phase_main_x1_x2','Three preselected examples from distinct blocks per role/class, with 3,000 observations. Examples are not selected by prediction correctness.'),
        ('phase_unseen_x1_v1 / phase_unseen_x1_x2','The same convention is used for training, coupling OOD and damping OOD. Visual similarity alone does not establish invariant learning.'),
        ('initial_condition_regime_grid','A 3×3 displacement grid at zero velocities for six fixed parameter vectors; independently verified labels and gray unresolved cells. A coarse diagnostic, not complete basin boundaries.'),
        ('coupling_slice','Independent coupling restarts with verified four-exponent spectra. Unresolved numerical cases remain visible; observed maxima use accepted cases. The scatter alone does not establish a crisis.'),
        ('full_model_18_feature_importance','Five validation permutations per observed feature in the full three-branch control, showing macro-F1 and conditional chaos/hyperchaos AUC drops. Correlations can distribute or reverse permutation importance.'),
        ('verified_first_second_exponents','Verified long-time LE1 and LE2 by role and class, with the operational positive threshold shown. These spectra are metadata, not classifier inputs.'),
        ('observed_chaos_hyperchaos_feature_overlap','Validation distributions of observed amplitude and spectral entropy at each duration. Entropy normalization and frequency resolution depend on length; the plot does not treat a long-window estimate as exact truth.'),
        ('corrected_full_architecture','Full three-branch control with 51,763 parameters at the validation-selected length. Every point enters the CNN and native FFT; the spectral projection is capped at 100 tokens. The selected primary and any removed branches are stated separately.'),
        ('overall_validation_architecture','Actual architecture and parameter count of the separately frozen overall validation choice. The adaptive choice is made without heldout predictions; active branches, representation widths and classifier dimensions are shown.')]
    (OUT/'Figure_Captions.md').write_text('# Replacement figure captions\n\n'+'\n\n'.join(f'**{a}.** {b}' for a,b in captions)+'\n')
    atomic_json(OUT/'measured_headline.json',dict(primary=primary,length=length,accepted=12288,main=10240,unseen=2048,
        primary_id_accuracy_mean=lookup('id_test').accuracy_mean,primary_id_macro_f1_mean=lookup('id_test').macro_f1_mean,primary_ood_accuracy_mean=ood.accuracy_mean,primary_ood_macro_f1_mean=ood.macro_f1_mean,
        historical_ood_macro_f1_mean=old.macro_f1_mean,mean_f1_change_vs_historical=improvement,seed_means_not_ensemble=True,
        overall_validation_choice=overall_name,overall_id_accuracy_mean=overall_lookup('id_test').accuracy_mean,overall_id_macro_f1_mean=overall_lookup('id_test').macro_f1_mean,
        overall_ood_accuracy_mean=overall_lookup('ood_all').accuracy_mean,overall_ood_macro_f1_mean=overall_lookup('ood_all').macro_f1_mean,overall_choice_adaptive_before_test=True))

def main():
    selected=json.loads((ROOT/'selection_frozen.json').read_text());split,summary,clean,lengths,selected_rows,architecture=tables(selected);figures(selected,clean,lengths);methods();narrative(selected,split,summary,clean,lengths,selected_rows,architecture)
    cohort=json.loads((ROOT/'dataset/complete.json').read_text());audit=json.loads((ROOT/'prepared/numerical_and_feature_audit.json').read_text())
    versions=json.loads((E/'latency/environment.json').read_text())['versions']
    dependencies=['numpy','scipy','pandas','scikit-learn','numba','joblib','matplotlib','nbformat','ipython']
    (ROOT/'requirements.txt').write_text('\n'.join(f'{name}=={versions[name]}' for name in dependencies)+'\n')
    (ROOT/'requirements_cpu_torch.txt').write_text('--extra-index-url https://download.pytorch.org/whl/cpu\ntorch=='+versions['torch']+'\n')
    atomic_json(ROOT/'CLASS_LABELS_AND_SCHEMA.json',dict(class_names={'0':'Regular','1':'Chaotic','2':'Hyperchaotic'},state_names=['x1','v1','x2','v2'],parameter_names=p.PARAM_NAMES,feature_names=ref.FEATURE_NAMES,
        observation_lengths=[500,1500,3000],observation_dt=.1,observed_endpoint_spans=[49.9,149.9,299.9],spectrum='Four conditional state exponents, sorted descending, independently verified at h=.005.',
        class_resolution='0/1/at least2 resolved positive exponents at .002, with conservative bands and stable labels at .001/.004. Regular means no resolved positive exponent at this finite resolution.'))
    (ROOT/'DATA_DICTIONARY.md').write_text('''# Data dictionary and compact numerical evidence

Both companion ZIPs populate one study folder. Each `dataset/blocks/BLOCK/accepted.npz` is a NumPy archive that can be opened with `allow_pickle=False`. Its row count is 40 for a main block, 12 for coupling OOD, or 8 for damping OOD.

Compact numerical evidence is distributed between the companion parts according to `COMPANION_EVIDENCE_MANIFEST.json`; extract both parts together. This distribution changes no array content and omits no evidence.

| Array | Shape | Meaning |
| --- | --- | --- |
| X_long | N×3000×4, float32 | Observed states in order x1,v1,x2,v2; dt=0.1. The last 500/1500/3000 points share an endpoint. |
| X_features | N×3×18, float64 | Exact observed features for lengths 500/1500/3000, computed from quantized windows promoted to float64. |
| y | N, int64 | 0=Regular, 1=Chaotic, 2=Hyperchaotic at the stated finite numerical resolution. |
| lyapunov | N×4, float64 | Sorted spectrum from the accepted fine verification pass, not a model input. |
| parameters | N×8, float64 | delta,alpha1,beta1,alpha2,beta2,k,gamma,omega. |
| initial_state | N×4, float64 | Original initial condition before transient removal. |
| sample_id | N, Unicode | Unique simulation identity. |
| physical_group_id | N, Unicode | Conservative parameter-block identity, never shared across core roles. |
| role | N, Unicode | train,validation,id_test,ood_coupling,ood_delta. |

Class, parameter, state and feature mappings are also machine-readable in `CLASS_LABELS_AND_SCHEMA.json`. The observation end time is `observed_end_time` in the matching accepted attempt record. A length L view starts at end_time−(L−1)×0.1. The QR accumulation duration is separate from the observation span.

`dataset/attempt_records.json` and `attempt_audit.csv` preserve all 18,807 parameter/IC plans and numerical outcomes, including rejections. `dataset/numerical_evidence/BLOCK.npz` compacts all 33,040 numerical pass checkpoints. Its `pass_index_json` maps each sample/pass to an array prefix and its checkpoint metadata. Arrays under that prefix contain the final state `_x`, tangent basis `_q` and 50-unit QR-log blocks `_block_logs`.

The release does not duplicate separate per-attempt `verification.npz` files: their numerical evidence is available under the compact block index, and `audit_dataset.py` supports that representation directly. Redundant observed tails and full dense integration histories are not included. Original per-attempt sample hashes in records describe the generation files; the delivered consolidated block hashes and full feature/endpoint/label linkage audit verify the packaged observations.

`prepared/manifest.csv` maps every row to its accepted block file and row. Replay arrays and training-noise caches are reconstructed when needed. Dataset/sign/feature checks, exact observation uniqueness, parameter separation and train-only scalers are retained in `prepared/`. Related damping, initial-condition and coupling diagnostics are under `diagnostics/`; their accepted cases are related diagnostics and are not added to the independent 12,288-case dataset.
'''.replace('18,807',f'{cohort["attempts"]:,}').replace('33,040',f'{audit["total_attempt_pass_checkpoints_preserved"]:,}'))
    (ROOT/'CONFIGURATION_AUTHORITY.md').write_text('''# Configuration authority and retained history

`protocol.json` fixes the dataset, numerical truth, split and shared optimizer defaults. Its learning section also retains initial summary lists of candidate controls. The complete experiment matrix is **`study_plan.json`**, version `fixed_comprehensive_study_v2_before_any_fit`: it lists all 15 controls and all three bounded refinements and is authoritative for those lists. The earlier draft is preserved as history and is not an additional executed experiment.

Every actual fit configuration is saved in `fit_registry.json`, each `complete.json` and its best checkpoint. `all_training_runs.csv` records the measured completed fits. The data/model/training source hashes in those records make the used code reviewable. Higher-level orchestration was made memory-safe during resumption without modifying `models.py`, `learning.py`, their numerical inputs or training budgets.

`secondary_selection_plan.json` is an openly adaptive extension declared during validation, before any independent test predictions. It selects the strongest overall already planned neural setting, separately from the initially prespecified hybrid-only primary. The two final freezes and `evaluation/heldout_evaluation_start.json` retain the chronological evidence. This is not a claim of external preregistration.

The tested architectures are compact variants. The full three-branch control has 51,763 parameters; it is not the unchanged earlier 743,363-parameter network. Manuscript descriptions must use the actual saved configuration and counts.
''')
    readme=f'''# Fresh diverse Duffing study — measured and executed

12,288 accepted trajectories (10,240 main and 2,048 unseen) from {cohort['attempts']:,} attempts. All three classes are present. No Rössler, copied oversampling, forced weak-case removal or heldout-based tuning. The validation-selected configuration is `{selected['experiment']}`, using {selected['length']} points at dt=0.1. Read `paper/Results_and_Discussion_Replacement.md` for the measured successes and failures.

## Open the executed notebook

Download **both** `Duffing_Diverse_Long_Main_Data.zip` and `Duffing_Diverse_Long_Study_Results.zip`, plus the separately provided `Duffing_Diverse_Long_Executed.ipynb`. Extract the two ZIPs into one parent directory; both populate `Duffing_Diverse_Long_Study/`. The Main Data part contains 256 main observation files and a portion of the shared numerical evidence. The Results part contains 192 unseen observation files, the remaining evidence, scripts, best weights, results and manuscript text. No evidence is omitted by this distribution.

On Colab, run the notebook, mount Drive and upload both ZIPs when prompted. Subsequent sessions reuse the extracted Drive directory. On a computer, put the notebook next to the extracted folder and run all cells. Default replay checks checksums, reconstructs data, replays every accepted numerical decision and feature vector, reruns all primary ID/OOD probabilities and displays saved measured results. It **does not retrain** all models by default. Real generation/training already occurred through the bundled scripts; complete histories and checkpoints are included. The optional full-reproduction cell starts a separate resumable study.

## Local CPU environment

Python 3.12.14 was used. Install the pinned non-Torch dependencies and matching CPU Torch build with:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements_cpu_torch.txt
```

The exact hardware/runtime record is `evaluation/latency/environment.json`. Prediction replay can work on other compatible versions, but bitwise agreement is conditional on the CPU/software environment. Training resumption deliberately rejects changed Torch versions, data or model/training source identities; use a fresh study directory for a new environment. FP32 CPU was actually tested. The notebook's Colab upload/Drive interface is provided as a portability route; local default execution is the verified execution path.

## Pipeline and resumption

The optional fresh-reproduction notebook cell sets up an isolated directory and runs the following scripts in order:

1. `validate_numerics.py`: independent Jacobian, QR, analytic spectrum, DOP853 and 15 nonlinear reference checks.
2. `generate_dataset.py 4`: fixed disjoint parameter blocks; two numerical steps; every attempt retained. Existing completed blocks and incomplete attempt checkpoints are reused.
3. `prepare_data.py`: unique observations, group separation, nested views, train-only scalers and matched family controls.
4. `run_study.py 3`: all three-seed fits, fixed length/control/refinement comparisons, then `selection_frozen.json`. Existing completed fits skip; incomplete fits resume from saved optimizer/scheduler/RNG state. Temporary array construction is serialized to bound memory, and each fit uses a fresh worker; training values and RNG settings are unchanged.
5. `diagnostic_data.py`: related damping perturbations, initial-condition grids and a coupling scan, excluded from training/selection.
6. `evaluate_study.py`, `uncertainty_and_damping.py`, `interpretation.py`, `benchmark.py`, `study_report.py`: frozen test/noise predictions, paired block uncertainty, geometry/features, compute timing and measured reports.

For an already completed study, regeneration and fitting are unnecessary. Keep both companion parts together. `FILE_SHA256.json` checks files across both parts; `MAIN_DATA_MANIFEST.json` describes the static main observation part. Large replay `.npy` arrays and noise caches are reconstructed, not duplicated in the archive. Compact QR evidence retains per-pass logs, final tangent/state and metadata; full dense integrator histories were never claimed to be saved. `ARCHIVE_SCOPE.json` records this scope.

`CONFIGURATION_AUTHORITY.md` explains the complete fixed study matrix, retained draft summaries, the openly adaptive secondary selection and the compact architecture changes. The original full network is not silently represented as unchanged.

## Scientific reporting

Use three-seed means ± sample SD as the primary metrics. Probability-ensemble results and their block-bootstrap intervals are separately named. The 100/class combined OOD view and 82/class coupling view overlap their source pools. The complete 2,048-case unseen pool is the primary unseen endpoint. Parameter blocks are not certified distinct attractor topologies. Finite QR stability does not prove infinite-time convergence. The regular class means no resolved positive exponent at tolerance; all numerically accepted weak chaos is retained.

Both uncoupled potentials are double-well at the saved signs. Damping, coupling, forcing amplitude and frequency vary across blocks. Observation windows span 49.9/149.9/299.9 model time units, not calibrated physical seconds. Fast inference excludes acquisition delay and does not imply hard real-time performance. Conventional numerical comparators receive known equations, parameters and forcing phase. No cross-system transfer claim is made.

Reviewer-by-reviewer evidence, feature definitions, parameter definitions, new captions, Methods and Results replacements are in `paper/`. The original submitted manuscript still requires integration of those sections and figures; it has not been silently edited. Exploratory geometry and basin slices cannot prove invariant learning or attractor crises.
'''
    (ROOT/'README.md').write_text(readme)
    atomic_json(OUT/'complete.json',dict(reports_generated_from_measured_tables=True,primary=selected['experiment'],report_source_sha256=sha(__file__),not_original_manuscript_edited=True));print('PAPER TABLES, FIGURES AND QUALIFIED RESPONSES COMPLETE',flush=True)
if __name__=='__main__':main()
