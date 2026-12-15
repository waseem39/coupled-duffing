"""Build an honest, fully executable artifact replay with optional fresh runs."""
from pathlib import Path
import json,shutil
import nbformat as nbf
import protocol as p
ROOT=p.ROOT;OUT=ROOT.parents[1]/'output';DEST=OUT/'Duffing_Diverse_Long_Study'

def main():
    selected=json.loads((ROOT/'selection_frozen.json').read_text());headline=json.loads((ROOT/'paper/measured_headline.json').read_text());cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    md(r'''# Fresh diverse Duffing study: executed results and reproducible analysis

**12,288 newly accepted trajectories; 10,240 main + 2,048 unseen Duffing.** Same-endpoint observation windows of 500, 1,500 and 3,000 points at Δt=0.1; no Rössler, no copied oversampling, no weak-case deletion.

The numerical generation and all model fits were actually executed by the bundled Python scripts. This notebook **replays the saved study**, checks its numerical evidence, reruns the selected model's predictions and displays the measured tables, histories and figures. It does not pretend that a replay retrains every network. Optional fresh generation/training appears at the end.

**Download both companion archives**: `Duffing_Diverse_Long_Main_Data.zip` and `Duffing_Diverse_Long_Study_Results.zip`. They extract into the same `Duffing_Diverse_Long_Study` folder. In Colab, run the next cells and upload both when prompted; the extracted folder persists in Drive. On a computer, extract both beside this notebook and run all cells. Default replay does not repeat the expensive generation or fitting.

All primary choices were frozen using training/validation data before test/OOD predictions. Parameter-family blocks are conservative sampling groups, not a certified count of distinct attractor topologies. Numerical labels are finite-time and tolerance-qualified. See the final limitations and reviewer map before using these results in the manuscript.

A separate **adaptive overall neural-model choice** was declared while validation controls were running and frozen before any test prediction. It does not replace the initially planned hybrid-only primary. Both results are reported, and the prediction helper can use either choice.''')
    code('''# Cell 1 — environment and optional dependencies
import os, sys, json, hashlib, zipfile, shutil, subprocess, importlib.util
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
required = {'numpy':'numpy','scipy':'scipy','pandas':'pandas','matplotlib':'matplotlib',
            'sklearn':'scikit-learn','numba':'numba','torch':'torch', 'joblib':'joblib'}
missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install',*missing])
import numpy as np, pandas as pd, torch
from IPython.display import display, Markdown, Image
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 100)
print('Runtime ready:', sys.version.split()[0], '| Torch:', torch.__version__)
print('Replay uses the saved CPU weights; exact training versions are in requirements.txt.')''')
    code('''# Cell 2 — find the study or extract BOTH companion archives
IN_COLAB = importlib.util.find_spec('google.colab') is not None if importlib.util.find_spec('google') else False
def study_ready(path):
    base=((path/'selection_frozen.json').exists() and (path/'FILE_SHA256.json').exists()
          and len(list((path/'dataset/blocks').glob('main*/accepted.npz')))==256
          and len(list((path/'dataset/blocks').glob('ood*/accepted.npz')))==192)
    if not base:return False
    evidence=path/'COMPANION_EVIDENCE_MANIFEST.json'
    return not evidence.exists() or all((path/relative).exists() for relative in json.loads(evidence.read_text())['files'])
override = os.environ.get('DUFFING_STUDY_DIR')
if override:
    STUDY = Path(override).expanduser().resolve()
elif IN_COLAB:
    from google.colab import drive, files
    drive.mount('/content/drive')
    BASE = Path('/content/drive/MyDrive/NEUCOM_Duffing_Revision/Fresh_Diverse_Long_Study')
    BASE.mkdir(parents=True,exist_ok=True)
    STUDY = BASE/'Duffing_Diverse_Long_Study'
    if not study_ready(STUDY):
        print('Upload BOTH ZIP files. No dataset regeneration is required.')
        uploaded = files.upload()
        for filename in uploaded:
            archive = Path(filename)
            if archive.suffix.lower() != '.zip': continue
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    target=(BASE/member.filename).resolve()
                    if not target.is_relative_to(BASE.resolve()):
                        raise ValueError('Unsafe archive path')
                z.extractall(BASE)
        del uploaded
        import gc
        gc.collect()
else:
    candidates=[Path.cwd()/'Duffing_Diverse_Long_Study',Path.cwd(),Path.cwd().parent/'Duffing_Diverse_Long_Study']
    STUDY=next((q for q in candidates if (q/'selection_frozen.json').exists()),candidates[0])
    if not study_ready(STUDY):
        archives=[Path.cwd()/name for name in ['Duffing_Diverse_Long_Main_Data.zip','Duffing_Diverse_Long_Study_Results.zip']]
        if not all(q.exists() for q in archives):
            raise FileNotFoundError('Place both companion ZIPs beside the notebook or extract them into one common folder.')
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    if not (Path.cwd()/member.filename).resolve().is_relative_to(Path.cwd().resolve()):
                        raise ValueError('Unsafe archive path')
                z.extractall(Path.cwd())
        STUDY=Path.cwd()/'Duffing_Diverse_Long_Study'
assert (STUDY/'selection_frozen.json').exists(), 'Complete results archive is missing.'
assert len(list((STUDY/'dataset/blocks').glob('main*/accepted.npz'))) == 256, 'Main-data archive is missing: extract BOTH ZIPs.'
sys.path.insert(0,str(STUDY))
print('Complete companion study folder found.')''')
    code('''# Cell 3 — verify the delivered files before using them
import protocol as protocol
import learning as learning
import models as models
import evaluate_study as evaluation
from generate_dataset import load_npz, sha, atomic_json
assert protocol.ROOT.resolve() == STUDY.resolve()
manifest_path=STUDY/'FILE_SHA256.json'
if manifest_path.exists():
    hashes=json.loads(manifest_path.read_text())
    failures=[name for name,digest in hashes.items() if not (STUDY/name).exists() or sha(STUDY/name)!=digest]
    assert not failures, f'Archive identity mismatch: {failures[:5]}'
    print('Archive SHA-256 checks passed:',len(hashes),'files across both parts.')
else:
    raise FileNotFoundError('FILE_SHA256.json is missing; use the complete results archive.')
SELECTED=json.loads((STUDY/'selection_frozen.json').read_text())
OVERALL=json.loads((STUDY/'overall_selection_frozen.json').read_text())
CHOICES={'hybrid_primary':SELECTED,'overall_validation':OVERALL}
for choice in CHOICES.values():
    for relative,digest in zip(choice['checkpoint_paths'],choice['checkpoint_sha256']):
        assert sha(STUDY/relative)==digest
assert OVERALL['plan_sha256']==sha(STUDY/'secondary_selection_plan.json')
print('Validation-selected checkpoint identities passed.')
print('Selected hybrid:',SELECTED['experiment'],'| Observed points:',SELECTED['length'])
print('Adaptive overall validation choice:',OVERALL['experiment'])''')
    md('''## Actual dataset, attempts and split

The role of a block was assigned before generation. Every accepted observation has one role for all three lengths. A block quota was fixed without looking at its class or any classifier's performance. There is no duplicated oversampling; training class weights handle imbalance. The full unseen pool is the primary generalization endpoint.''')
    code('''# Cell 4 — display actual counts and all numerical rejection statuses
display(pd.read_csv(STUDY/'paper/split_counts.csv'))
dataset_info=json.loads((STUDY/'dataset/complete.json').read_text())
display(pd.DataFrame([{'status':s,'attempts':n} for s,n in dataset_info['statuses'].items()]))
assert dataset_info['accepted'] >= 10000
print('Accepted:',dataset_info['accepted'],'of',dataset_info['attempts'],'attempts.')
print('Main = 10,240; unseen = 2,048. Balanced views overlap the unseen pool.')
display(pd.DataFrame.from_dict(json.loads((STUDY/'evaluation/evaluation_view_counts.json').read_text()),orient='index'))''')
    md(r'''## Equations and numerical ground truth

$$\dot x_1=v_1,\quad \dot v_1=-\delta v_1+\alpha_1x_1-\beta_1x_1^3+k(x_2-x_1)+\gamma\cos(\omega t),$$
$$\dot x_2=v_2,\quad \dot v_2=-\delta v_2-\alpha_2x_2-\beta_2x_2^3-k(x_2-x_1).$$

Both uncoupled potentials are **double-well** at the saved signs: $V_1=-\alpha_1x_1^2/2+\beta_1x_1^4/4$, $V_2=\alpha_2x_2^2/2+\beta_2x_2^4/4$, with $\alpha_1>0$, $\alpha_2<0$, $\beta_i>0$. Coupling is $k$; forcing amplitude is $\gamma$.

Float64 RK4 integrates the four-state flow and full 4×4 variational matrix, with two-pass QR every 0.5 model unit. Primary h=0.01 and independently restarted verification h=0.005 must agree. Transient=300; accumulated LE duration=1,000–20,000; empirical full/half/quarter convergence checks and the trace identity are required. Regular/Chaotic/Hyperchaotic mean 0/1/at least2 resolved positive exponents at tolerance 0.002; the label must survive 0.001/0.004 thresholds. Unresolved cases are rejected and audited. These are finite numerical labels, not infinite-time proofs. No entropy, amplitude feature or prediction establishes the label.

The exact spans of 500/1500/3000 observed points are **49.9/149.9/299.9 model time units**. These are separate from QR accumulation time. No physical calibration to seconds is assumed.''')
    cells[-1].source += r'''

The tangent equation is $\dot\Phi=J\Phi$, where
$$J=\begin{pmatrix}0&1&0&0\\\alpha_1-k-3\beta_1x_1^2&-\delta&k&0\\0&0&0&1\\k&0&-\alpha_2-k-3\beta_2x_2^2&-\delta\end{pmatrix},$$
and the post-transient estimate is $\lambda_i(D)=D^{-1}\sum_n\log|R_{ii}^{(n)}|$. Both the state and tangent equations are integrated; none of these spectral values is supplied to the neural network.
'''
    code('''# Cell 5 — parameter meanings and independent solver validation
display(pd.read_csv(STUDY/'paper/parameter_definitions.csv'))
gate=json.loads((STUDY/'validation/numerical_gate.json').read_text())
assert gate['passed'] and gate['numerical_source_sha256']==sha(STUDY/'numerics.py')
display(pd.DataFrame(gate['tests']))
display(pd.read_csv(STUDY/'paper/numerical_duration_summary.csv'))
print('Independent numerical gate:',gate['passed'])''')
    code('''# Cell 6 — reconstruct portable replay arrays from accepted observations
import prepare_data
prepare_data.main()
PREP=STUDY/'prepared'
split=load_npz(PREP/'split_indices.npz')
ids=np.load(PREP/'sample_id.npy');groups=np.load(PREP/'groups.npy');labels=np.load(PREP/'y.npy')
for a in ['train','validation','id_test','ood_coupling','ood_delta']:
    for b in ['train','validation','id_test','ood_coupling','ood_delta']:
        if a>=b:continue
        assert not (set(ids[split[a]])&set(ids[split[b]]))
        assert not (set(groups[split[a]])&set(groups[split[b]]))
for length in [500,1500,3000]:
    scale=load_npz(PREP/f'scalers_{length}.npz')
    assert np.array_equal(scale['fit_sample_id'],ids[split['train']])
print('Disjoint simulations, disjoint parameter blocks and training-only scaler identities passed.')''')
    code('''# Cell 7 — replay ALL accepted numerical decisions and all observed features
# Reads compact QR evidence from the release, not just a stored pass flag.
import audit_dataset
audit_dataset.main()
audit=json.loads((PREP/'numerical_and_feature_audit.json').read_text())
assert audit['passed'] and audit['independent_pass_decisions_replayed']==2*dataset_info['accepted']
display(pd.DataFrame([audit]).T.rename(columns={0:'measured_value'}))''')
    code('''# Cell 8 — quantify parameter-block coverage and separation
display(pd.read_csv(PREP/'coverage_by_class_and_block.csv'))
display(pd.DataFrame.from_dict(json.loads((PREP/'complete.json').read_text())['parameter_nearest_training_distances'],orient='index'))
display(pd.read_csv(STUDY/'paper/matched_family_control_coverage.csv'))
print('Blocks are sampling groups; these numbers do not certify distinct topological attractors.')''')
    md('''## Fixed study plan and real training records

The fixed comparison uses seeds42/123/2026, FP32, batch64, AdamW, lr0.001, weight decay0.0001, label smoothing0.03, dropout0.2, gradient clipping1, at most30epochs and early stopping patience8. Every unique training row is visited once per epoch. Validation selects length, the base hybrid and one of the three declared refinements; no independent test predictions are computed until the checkpoint identities are frozen.

The spectral Transformer uses a native full-window Hann FFT followed by five-bin projection and at most100 averaged tokens. The raw CNN sees every observed point. It therefore **does not** use a 3,000-token full attention matrix. The exact architecture and training histories below replace inconsistent historical descriptions.''')
    code('''# Cell 9 — verify completed fits and inspect architecture/training budget
all_runs=pd.read_csv(STUDY/'all_training_runs.csv')
registry=json.loads((STUDY/'fit_registry.json').read_text())
checks=[]
for name,cfg in registry.items():
    net=models.build(cfg);count=sum(q.numel() for q in net.parameters())
    for seed in protocol.LEARNING['seeds']:
        folder=STUDY/f'fits/{name}/seed_{seed}'
        info=json.loads((folder/'complete.json').read_text())
        cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        assert info['parameters']==count and info['cfg']==cfg
        net.load_state_dict(cp['model'],strict=True)
        assert cp['identity']['model_source_sha256']==sha(STUDY/'models.py')
        assert cp['identity']['training_source_sha256']==sha(STUDY/'learning.py')
        assert info['best_checkpoint_sha256']==sha(folder/'best.pt')
        checks.append({'experiment':name,'seed':seed,'best_epoch':info['best_epoch'],
                       'epochs':info['epochs_completed'],'parameters':count,'validation_macro_f1':info['validation_macro_f1']})
display(pd.DataFrame(checks))
display(pd.read_csv(STUDY/'paper/architecture_and_training_cost.csv'))
print('Completed neural fits:',len(checks),'— their training was executed and saved, not repeated by this replay.')''')
    cells[-1].source += "\ndisplay(Image(filename=str(STUDY/'figures/corrected_full_architecture.png'),width=1100))\ndisplay(Image(filename=str(STUDY/'figures/overall_validation_architecture.png'),width=1100))\n"
    code('''# Cell 10 — show the measured validation decisions
display(pd.read_csv(STUDY/'length_validation_summary.csv'))
display(pd.read_csv(STUDY/'primary_validation_selection.csv'))
print('Frozen decision:',SELECTED['experiment'])
print('Selection basis:',SELECTED['selection_basis'])
print('Freeze timestamp:',SELECTED['frozen_utc'])
display(Image(filename=str(STUDY/'figures/matched_observation_length.png'),width=1100))''')
    md('''## Training, validation, main test and unseen results

The first table gives **means ± sample SD over three independently trained seeds**. The confusion matrices and ROC plots are a **separate probability ensemble**. Training values use the saved validation-selected weights with dropout disabled. Balanced unseen views reuse prespecified cases from the main unseen pool; they do not add independent samples.''')
    code('''# Cell 11 — actual primary train/validation/ID/OOD accuracy and macro-F1
display(pd.read_csv(STUDY/'paper/primary_display_table.csv'))
display(Markdown('**Separate adaptive overall validation choice:** '+OVERALL['experiment']))
display(pd.read_csv(STUDY/'paper/overall_validation_choice_display_table.csv'))
display(pd.read_csv(STUDY/'paper/primary_train_validation_test_ood.csv'))
display(Image(filename=str(STUDY/'figures/primary_learning_curves.png'),width=1000))
display(Image(filename=str(STUDY/'figures/overall_learning_curves.png'),width=1000))''')
    code('''# Cell 12 — independently rerun BOTH frozen choices on ALL ID and OOD cases
# This exercises the shipped source, scalers, observations and weights.
learning.setup()
NETWORKS={};replay=[]
for choice in CHOICES.values():
    name=choice['experiment']
    if name in NETWORKS:continue
    description=dict(cfg=choice['cfg'],kind='neural',paths=[STUDY/q for q in choice['checkpoint_paths']])
    NETWORKS[name]=evaluation.load_models(description)
    for role in ['id_test','ood_all']:
        data=evaluation.case(role)
        xx,ff=evaluation.inputs(data,choice['cfg'])
        calculated=np.stack([learning.predict(net,torch.from_numpy(xx),torch.from_numpy(ff)) for net in NETWORKS[name]])
        saved=load_npz(STUDY/f'evaluation/predictions/{name}/{role}_clean.npz')
        assert np.array_equal(data['sample_id'],saved['sample_id'])
        error=float(np.max(np.abs(calculated-saved['probability'])))
        assert error<2e-6, f'Prediction replay discrepancy: {error}'
        replay.append(dict(experiment=name,role=role,rows=len(data['y']),maximum_probability_error=error,
                           ensemble_macro_f1=evaluation.scores(data['y'],calculated.mean(0),data['lyapunov'])['macro_f1']))
networks=NETWORKS[SELECTED['experiment']]
atomic_json(STUDY/'runtime_checks/notebook_prediction_replay.json',dict(checks=replay,passed=True))
display(pd.DataFrame(replay))''')
    code('''# Cell 13 — confusion matrices and ensemble ROC
display(Image(filename=str(STUDY/'figures/primary_confusions.png'),width=1100))
display(Image(filename=str(STUDY/'figures/primary_ensemble_roc.png'),width=1000))
display(Image(filename=str(STUDY/'figures/overall_confusions.png'),width=1100))
display(Image(filename=str(STUDY/'figures/overall_ensemble_roc.png'),width=1000))''')
    code('''# Cell 14 — length comparisons on the SAME simulations and test cases
length_table=pd.read_csv(STUDY/'paper/length_comparisons.csv')
display(length_table[['model','length','role','accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
paired=pd.read_csv(STUDY/'evaluation/paired_parameter_block_bootstrap.csv')
display(paired[paired.comparison.str.contains('_vs_500')])''')
    code('''# Cell 15 — required branch ablations, recurrent and classical baselines
clean=pd.read_csv(STUDY/'paper/all_clean_comparisons.csv')
names=[n for n in clean.experiment.unique() if n.startswith('control_') or n.startswith('feature_') or n.startswith('final_policy_')]
display(clean[clean.experiment.isin(names)&clean.role.isin(['validation','id_test','ood_all','ood_balanced_all'])][['experiment','role','accuracy_mean','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
display(Image(filename=str(STUDY/'figures/ablation_and_unseen_comparison.png'),width=1000))''')
    code('''# Cell 16 — historical predictor and matched supervised-family controls
names=['legacy_frozen_500','length_500_cnn_transformer',SELECTED['experiment'],'family_concentrated','family_diverse']
display(clean[clean.experiment.isin(names)&clean.role.isin(['id_test','ood_all','ood_balanced_all'])][['experiment','role','accuracy_mean','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
display(paired[paired.comparison.isin(['primary_vs_legacy','new500_vs_legacy','diverse_vs_concentrated'])])
print('Historical/new contrast changes data size and training as well as coverage.')
print('750-case family controls have matched class counts and shared training-only scalers.')
print('Bootstrap resamples whole parameter blocks; conditional ensemble intervals are exploratory.')''')
    code('''# Cell 17 — weak/strong chaos, small LE2 and directional C/H errors
strata=pd.read_csv(STUDY/'evaluation/weak_and_second_exponent_strata.csv')
display(strata[strata.experiment.eq(SELECTED['experiment'])].groupby(['role','stratum']).agg(support=('support','first'),recall_mean=('recall','mean'),recall_sd=('recall','std')).reset_index())
directions=pd.read_csv(STUDY/'evaluation/class_error_directions.csv')
display(directions[directions.experiment.eq(SELECTED['experiment'])&directions.role.isin(['id_test','ood_all'])].groupby(['role','true_class','predicted_class']).agg(support=('support','first'),fraction_mean=('fraction','mean')).reset_index())
print('Weak cases remain in all headline results. Diagnostic cutoffs do not relabel them.')''')
    cells[-1].source += '''\ndisplay(pd.read_csv(STUDY/'interpretation/observation_lyapunov_timescales.csv'))
display(Image(filename=str(STUDY/'interpretation/figures/verified_first_second_exponents.png'),width=1100))
display(Image(filename=str(STUDY/'interpretation/figures/observed_chaos_hyperchaos_feature_overlap.png'),width=1100))
print('Span × verified exponent is a diagnostic growth timescale, not a classification guarantee.')
'''
    code('''# Cell 18 — independent damping shifts and related damping perturbations
delta=pd.read_csv(STUDY/'evaluation/damping_conditional_metrics.csv')
display(delta[delta.experiment.eq(SELECTED['experiment'])].groupby(['role','delta_low','delta_high']).agg(rows=('n','first'),macro_f1_present_mean=('macro_f1_present','mean'),chaotic_recall_mean=('recall_1','mean')).reset_index())
display(pd.read_csv(STUDY/'evaluation/controlled_damping_responses.csv'))
display(pd.read_csv(STUDY/'evaluation/numerical_acceptance_by_damping.csv'))
display(pd.read_csv(STUDY/'paper/unseen_subdomain_coverage.csv'))
display(Image(filename=str(STUDY/'figures/damping_conditional_errors.png'),width=1000))
print('Same-parent perturbations are related diagnostics, not extra independent test cases.')
counts=json.loads((STUDY/'evaluation/evaluation_view_counts.json').read_text())
print('Low-damping OOD chaotic count:',counts['ood_delta_low']['counts'][1],
      '| High-damping OOD hyperchaotic count:',counts['ood_delta_high']['counts'][2])
print('Absent and sparse subclass counts cannot support broad individual-recall claims.')''')
    code('''# Cell 19 — paired AWGN tests, including unsuccessful outcomes
noise=pd.read_csv(STUDY/'evaluation/seed_mean_sd.csv')
display(noise[noise.condition.ne('clean')][['experiment','role','condition','accuracy_mean','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
display(Image(filename=str(STUDY/'figures/paired_awgn_robustness.png'),width=1100))
display(Image(filename=str(STUDY/'figures/additional_noise_baselines.png'),width=1100))
print('Same corruption per model; features recomputed; 3 noise draws averaged within each seed.')''')
    code('''# Cell 20 — phase-space train/heldout comparisons
display(pd.read_csv(STUDY/'interpretation/phase_space_distances.csv'))
for filename in ['phase_main_x1_v1','phase_main_x1_x2','phase_unseen_x1_v1','phase_unseen_x1_x2']:
    display(Image(filename=str(STUDY/f'interpretation/figures/{filename}.png'),width=1000))
print('Examples were chosen by fixed IDs from distinct blocks, not by prediction success.')''')
    code('''# Cell 21 — observed geometry and limited initial-condition diagnostics
display(pd.read_csv(STUDY/'interpretation/effective_parameter_block_coverage.csv'))
for filename in ['observed_feature_geometry_500','observed_feature_geometry_3000','initial_condition_regime_grid','coupling_slice']:
    display(Image(filename=str(STUDY/f'interpretation/figures/{filename}.png'),width=1000))
display(pd.read_csv(STUDY/'interpretation/verified_coupling_slice.csv'))
print('Coarse grids and finite scans do not establish complete basin boundaries or an attractor crisis.')''')
    code('''# Cell 22 — exact 18 features and measured importance
display(pd.read_csv(STUDY/'paper/feature_definitions.csv'))
display(pd.read_csv(STUDY/'interpretation/feature_importance_summary.csv').sort_values('chaotic_hyper_auc_drop_mean',ascending=False))
for filename in ['full_model_18_feature_importance','training_feature_correlations']:
    display(Image(filename=str(STUDY/f'interpretation/figures/{filename}.png'),width=1000))
display(Markdown(json.loads((STUDY/'interpretation/feature_importance_scope.json').read_text())['limitation']))
print('No sample/permutation entropy or fractal dimension is supplied as an input feature.')''')
    code('''# Cell 23 — measured compute latency, hardware and known-equation comparators
display(pd.read_csv(STUDY/'evaluation/latency/cpu_latency.csv'))
display(pd.read_csv(STUDY/'evaluation/latency/known_equation_short_summary.csv'))
display(pd.read_csv(STUDY/'evaluation/latency/known_equation_full_spectrum.csv'))
hardware=json.loads((STUDY/'evaluation/latency/environment.json').read_text())
display(pd.DataFrame([{'item':key,'value':str(value)} for key,value in hardware.items()]))
print('Observation acquisition delay:',(SELECTED['length']-1)*.1,'model time units, additional to compute.')
print('Numerical comparators know parameters and forcing phase. No hard real-time guarantee is inferred.')''')
    md('''## Reviewer response, measured writing and limits

The following files provide replacement Methods/Results text and figure captions. They distinguish work executed here from statements that still require manuscript integration. Phase comparisons do not prove invariant learning; finite numerical convergence does not prove infinite-time behavior; secondary OOD views overlap; hard real-time and cross-system generalization are not claimed.''')
    code('''# Cell 24 — item-by-item reviewer evidence and manuscript-ready text
display(pd.read_csv(STUDY/'paper/reviewer_response_map.csv'))
display(Markdown((STUDY/'paper/Results_and_Discussion_Replacement.md').read_text()))
print('Also included: Methods_Replacement.md and Figure_Captions.md in paper/.')''')
    md('''## Optional fresh reproduction and resumption

The saved generation, fit and final-checkpoint files allow resumption. The default notebook does not recompute them. To start a **fresh full reproduction**, set `RUN_FRESH_FULL_STUDY=True` below. A separate directory is created; completed numerical generation/fits in that directory are reused after disconnection. It can take substantial CPU time. Do not change the frozen sources while resuming a run. For a changed protocol, use another directory and label the resulting study separately.''')
    code('''# Cell 25 — OPTIONAL; false by default (all results above already exist)
RUN_FRESH_FULL_STUDY=False
WORKERS=3
if RUN_FRESH_FULL_STUDY:
    FRESH=STUDY.parent/'Duffing_Diverse_Long_Fresh_Reproduction'
    FRESH.mkdir(parents=True,exist_ok=True)
    for source in STUDY.glob('*.py'):shutil.copy2(source,FRESH/source.name)
    for filename in ['protocol.json','study_plan.json']:
        shutil.copy2(STUDY/filename,FRESH/filename)
    # The numerical calibration bank is not part of any new training/test cohort.
    for directory in ['validation','legacy_baseline','reviewer_comments']:
        shutil.copytree(STUDY/directory,FRESH/directory,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('physics_*') if directory=='validation' else None)
    env=os.environ.copy()
    steps=[['validate_numerics.py'],['generate_dataset.py',str(WORKERS)],['prepare_data.py'],['run_study.py',str(WORKERS)],
           ['diagnostic_data.py'],['evaluate_study.py'],['uncertainty_and_damping.py'],
           ['interpretation.py'],['benchmark.py'],['study_report.py']]
    for step in steps:
        subprocess.run([sys.executable,str(FRESH/step[0]),*step[1:]],cwd=FRESH,env=env,check=True)
    print('Fresh full reproduction complete. Its independent outputs are under:',FRESH.name)
else:
    print('Fresh reproduction disabled. The saved study and its default replay are complete.')''')
    md('''## Use the frozen predictor on an observed Duffing window

The helper below accepts the four state channels in order `(x1,v1,x2,v2)`, sampled every0.1 model unit, with at least the selected number of points. It returns the probability ensemble and predicted class. Its probabilities are not calibrated uncertainty or an independently verified Lyapunov label. No model can guarantee a correct regime for an arbitrary unknown or shifted window.''')
    code('''# Cell 26 — reusable prediction helper; demonstration uses an existing heldout case
def classify_observed_duffing(observed,choice='overall_validation'):
    import numeric_reference as feature_core
    observed=np.asarray(observed,dtype=np.float32)
    if choice not in CHOICES:raise ValueError('Choose overall_validation or hybrid_primary.')
    chosen=CHOICES[choice];length=chosen['length']
    if observed.ndim!=2 or observed.shape[1]!=4 or len(observed)<length or not np.isfinite(observed).all():
        raise ValueError(f'Provide finite (T,4) data with T>={length}, at dt=.1.')
    observed=observed[-length:][None]
    scale=load_npz(PREP/f'scalers_{length}.npz')
    feat=feature_core.extract_features(observed[0].astype(float),.1)[None]
    xx=learning.standardize(observed,scale,chosen['cfg']['normalization'])
    ff=((feat-scale['feature_mean'])/scale['feature_scale']).astype(np.float32)
    probability=np.mean([learning.predict(net,torch.from_numpy(xx),torch.from_numpy(ff))[0] for net in NETWORKS[chosen['experiment']]],axis=0)
    return {'model':chosen['experiment'],'selection_profile':choice,'prediction':['Regular','Chaotic','Hyperchaotic'][int(probability.argmax())],
            'probabilities':dict(zip(['Regular','Chaotic','Hyperchaotic'],map(float,probability))),
            'ground_truth_verified_by_this_helper':False}
example=evaluation.case('id_test')
display(classify_observed_duffing(example['X_long'][0]))
print('Default notebook replay finished; all displayed scores originate from measured saved predictions.')''')
    nb=nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12.14'),study_id='duffing_diverse_long_windows_20261112',primary_experiment=selected['experiment'],output_scope='Real in-process CPU replay; simulations and fits actually executed by the bundled scripts.'))
    nbf.validate(nb);DEST.mkdir(exist_ok=True,parents=True);path=DEST/'Duffing_Diverse_Long_Executed.ipynb';nbf.write(nb,path);print(path)
    assert (ROOT/'execute_notebook_inprocess.py').exists(), 'The bundled in-process executor is required for local socket-free execution.'
if __name__=='__main__':main()
