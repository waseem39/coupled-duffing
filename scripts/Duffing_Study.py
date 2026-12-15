"""Replay validation, inference, metrics and diagnostics from the v1.0.0 assets."""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd(),
                        help="Directory containing both ZIPs or the extracted study folder")
    parser.add_argument("--fresh", action="store_true", help="Also launch an expensive fresh study")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Use normal Python without -O and at least one worker.")
    import os, sys, json, zipfile, shutil, subprocess
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    os.environ.setdefault("OMP_NUM_THREADS","1")
    import numpy as np, pandas as pd, torch
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 100)
    def display(value):
        print(value.to_string() if isinstance(value, pd.DataFrame) else value)
    def Image(filename, width=None):
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)
        return "Figure: " + filename
    Markdown = str


    base = args.data_dir.expanduser().resolve()
    STUDY = base / "Duffing_Diverse_Long_Study"
    if not (STUDY / "FILE_SHA256.json").exists():
        archives = [base / ("Duffing_Diverse_Long_" + part + ".zip") for part in ("Main_Data", "Study_Results")]
        for path in archives:
            if not path.is_file():
                raise FileNotFoundError(path)
        for path in archives:
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    if not (base/item.filename).resolve().is_relative_to(STUDY.resolve()):
                        raise ValueError("Unexpected archive member: " + item.filename)
                archive.extractall(base)
    sys.path.insert(0, str(STUDY))


    # Cell 3 — verify the delivered files before using them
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
    print('Adaptive overall validation choice:',OVERALL['experiment'])
    (STUDY/'runtime_checks').mkdir(exist_ok=True)


    # Cell 4 — display actual counts and all numerical rejection statuses
    display(pd.read_csv(STUDY/'paper/split_counts.csv'))
    dataset_info=json.loads((STUDY/'dataset/complete.json').read_text())
    display(pd.DataFrame([{'status':s,'attempts':n} for s,n in dataset_info['statuses'].items()]))
    assert dataset_info['accepted'] >= 10000
    print('Accepted:',dataset_info['accepted'],'of',dataset_info['attempts'],'attempts.')
    print('Main = 10,240; unseen = 2,048. Balanced views overlap the unseen pool.')
    display(pd.DataFrame.from_dict(json.loads((STUDY/'evaluation/evaluation_view_counts.json').read_text()),orient='index'))

    # Cell 5 — parameter meanings and independent solver validation
    display(pd.read_csv(STUDY/'paper/parameter_definitions.csv'))
    gate=json.loads((STUDY/'validation/numerical_gate.json').read_text())
    assert gate['passed'] and gate['numerical_source_sha256']==sha(STUDY/'numerics.py')
    display(pd.DataFrame(gate['tests']))
    display(pd.read_csv(STUDY/'paper/numerical_duration_summary.csv'))
    print('Independent numerical gate:',gate['passed'])

    # Cell 6 — reconstruct portable replay arrays from accepted observations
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
    print('Disjoint simulations, disjoint parameter blocks and training-only scaler identities passed.')

    # Cell 7 — replay ALL accepted numerical decisions and all observed features
    # Reads compact QR evidence from the release, not just a stored pass flag.
    import audit_dataset
    audit_dataset.main()
    audit=json.loads((PREP/'numerical_and_feature_audit.json').read_text())
    assert audit['passed'] and audit['independent_pass_decisions_replayed']==2*dataset_info['accepted']
    display(pd.DataFrame([audit]).T.rename(columns={0:'measured_value'}))

    # Cell 8 — quantify parameter-block coverage and separation
    display(pd.read_csv(PREP/'coverage_by_class_and_block.csv'))
    display(pd.DataFrame.from_dict(json.loads((PREP/'complete.json').read_text())['parameter_nearest_training_distances'],orient='index'))
    display(pd.read_csv(STUDY/'paper/matched_family_control_coverage.csv'))
    print('Blocks are sampling groups; these numbers do not certify distinct topological attractors.')

    # Cell 9 — verify completed fits and inspect architecture/training budget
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
    print('Completed neural fits:',len(checks),'— their training was executed and saved, not repeated by this replay.')
    display(Image(filename=str(STUDY/'figures/corrected_full_architecture.png'),width=1100))
    display(Image(filename=str(STUDY/'figures/overall_validation_architecture.png'),width=1100))


    # Cell 10 — show the measured validation decisions
    display(pd.read_csv(STUDY/'length_validation_summary.csv'))
    display(pd.read_csv(STUDY/'primary_validation_selection.csv'))
    print('Frozen decision:',SELECTED['experiment'])
    print('Selection basis:',SELECTED['selection_basis'])
    print('Freeze timestamp:',SELECTED['frozen_utc'])
    display(Image(filename=str(STUDY/'figures/matched_observation_length.png'),width=1100))

    # Cell 11 — actual primary train/validation/ID/OOD accuracy and macro-F1
    display(pd.read_csv(STUDY/'paper/primary_display_table.csv'))
    display(Markdown('**Separate adaptive overall validation choice:** '+OVERALL['experiment']))
    display(pd.read_csv(STUDY/'paper/overall_validation_choice_display_table.csv'))
    display(pd.read_csv(STUDY/'paper/primary_train_validation_test_ood.csv'))
    display(Image(filename=str(STUDY/'figures/primary_learning_curves.png'),width=1000))
    display(Image(filename=str(STUDY/'figures/overall_learning_curves.png'),width=1000))

    # Cell 12 — independently rerun BOTH frozen choices on ALL ID and OOD cases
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
    display(pd.DataFrame(replay))

    # Cell 13 — confusion matrices and ensemble ROC
    display(Image(filename=str(STUDY/'figures/primary_confusions.png'),width=1100))
    display(Image(filename=str(STUDY/'figures/primary_ensemble_roc.png'),width=1000))
    display(Image(filename=str(STUDY/'figures/overall_confusions.png'),width=1100))
    display(Image(filename=str(STUDY/'figures/overall_ensemble_roc.png'),width=1000))

    # Cell 14 — length comparisons on the SAME simulations and test cases
    length_table=pd.read_csv(STUDY/'paper/length_comparisons.csv')
    display(length_table[['model','length','role','accuracy_mean','accuracy_std','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
    paired=pd.read_csv(STUDY/'evaluation/paired_parameter_block_bootstrap.csv')
    display(paired[paired.comparison.str.contains('_vs_500')])

    # Cell 15 — required branch ablations, recurrent and classical baselines
    clean=pd.read_csv(STUDY/'paper/all_clean_comparisons.csv')
    names=[n for n in clean.experiment.unique() if n.startswith('control_') or n.startswith('feature_') or n.startswith('final_policy_')]
    display(clean[clean.experiment.isin(names)&clean.role.isin(['validation','id_test','ood_all','ood_balanced_all'])][['experiment','role','accuracy_mean','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
    display(Image(filename=str(STUDY/'figures/ablation_and_unseen_comparison.png'),width=1000))

    # Cell 16 — historical predictor and matched supervised-family controls
    names=['legacy_frozen_500','length_500_cnn_transformer',SELECTED['experiment'],'family_concentrated','family_diverse']
    display(clean[clean.experiment.isin(names)&clean.role.isin(['id_test','ood_all','ood_balanced_all'])][['experiment','role','accuracy_mean','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
    display(paired[paired.comparison.isin(['primary_vs_legacy','new500_vs_legacy','diverse_vs_concentrated'])])
    print('Historical/new contrast changes data size and training as well as coverage.')
    print('750-case family controls have matched class counts and shared training-only scalers.')
    print('Bootstrap resamples whole parameter blocks; conditional ensemble intervals are exploratory.')

    # Cell 17 — weak/strong chaos, small LE2 and directional C/H errors
    strata=pd.read_csv(STUDY/'evaluation/weak_and_second_exponent_strata.csv')
    display(strata[strata.experiment.eq(SELECTED['experiment'])].groupby(['role','stratum']).agg(support=('support','first'),recall_mean=('recall','mean'),recall_sd=('recall','std')).reset_index())
    directions=pd.read_csv(STUDY/'evaluation/class_error_directions.csv')
    display(directions[directions.experiment.eq(SELECTED['experiment'])&directions.role.isin(['id_test','ood_all'])].groupby(['role','true_class','predicted_class']).agg(support=('support','first'),fraction_mean=('fraction','mean')).reset_index())
    print('Weak cases remain in all headline results. Diagnostic cutoffs do not relabel them.')
    display(pd.read_csv(STUDY/'interpretation/observation_lyapunov_timescales.csv'))
    display(Image(filename=str(STUDY/'interpretation/figures/verified_first_second_exponents.png'),width=1100))
    display(Image(filename=str(STUDY/'interpretation/figures/observed_chaos_hyperchaos_feature_overlap.png'),width=1100))
    print('Span × verified exponent is a diagnostic growth timescale, not a classification guarantee.')


    # Cell 18 — independent damping shifts and related damping perturbations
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
    print('Absent and sparse subclass counts cannot support broad individual-recall claims.')

    # Cell 19 — paired AWGN tests, including unsuccessful outcomes
    noise=pd.read_csv(STUDY/'evaluation/seed_mean_sd.csv')
    display(noise[noise.condition.ne('clean')][['experiment','role','condition','accuracy_mean','macro_f1_mean','macro_f1_std','recall_1_mean','recall_2_mean']])
    display(Image(filename=str(STUDY/'figures/paired_awgn_robustness.png'),width=1100))
    display(Image(filename=str(STUDY/'figures/additional_noise_baselines.png'),width=1100))
    print('Same corruption per model; features recomputed; 3 noise draws averaged within each seed.')

    # Cell 20 — phase-space train/heldout comparisons
    display(pd.read_csv(STUDY/'interpretation/phase_space_distances.csv'))
    for filename in ['phase_main_x1_v1','phase_main_x1_x2','phase_unseen_x1_v1','phase_unseen_x1_x2']:
        display(Image(filename=str(STUDY/f'interpretation/figures/{filename}.png'),width=1000))
    print('Examples were chosen by fixed IDs from distinct blocks, not by prediction success.')

    # Cell 21 — observed geometry and limited initial-condition diagnostics
    display(pd.read_csv(STUDY/'interpretation/effective_parameter_block_coverage.csv'))
    for filename in ['observed_feature_geometry_500','observed_feature_geometry_3000','initial_condition_regime_grid','coupling_slice']:
        display(Image(filename=str(STUDY/f'interpretation/figures/{filename}.png'),width=1000))
    display(pd.read_csv(STUDY/'interpretation/verified_coupling_slice.csv'))
    print('Coarse grids and finite scans do not establish complete basin boundaries or an attractor crisis.')

    # Cell 22 — exact 18 features and measured importance
    display(pd.read_csv(STUDY/'paper/feature_definitions.csv'))
    display(pd.read_csv(STUDY/'interpretation/feature_importance_summary.csv').sort_values('chaotic_hyper_auc_drop_mean',ascending=False))
    for filename in ['full_model_18_feature_importance','training_feature_correlations']:
        display(Image(filename=str(STUDY/f'interpretation/figures/{filename}.png'),width=1000))
    display(Markdown(json.loads((STUDY/'interpretation/feature_importance_scope.json').read_text())['limitation']))
    print('No sample/permutation entropy or fractal dimension is supplied as an input feature.')

    # Cell 23 — measured compute latency, hardware and known-equation comparators
    display(pd.read_csv(STUDY/'evaluation/latency/cpu_latency.csv'))
    display(pd.read_csv(STUDY/'evaluation/latency/known_equation_short_summary.csv'))
    display(pd.read_csv(STUDY/'evaluation/latency/known_equation_full_spectrum.csv'))
    hardware=json.loads((STUDY/'evaluation/latency/environment.json').read_text())
    display(pd.DataFrame([{'item':key,'value':str(value)} for key,value in hardware.items()]))
    print('Observation acquisition delay:',(SELECTED['length']-1)*.1,'model time units, additional to compute.')
    print('Numerical comparators know parameters and forcing phase. No hard real-time guarantee is inferred.')

    # Cell 24 — inspect the observed class definitions
    print({0:'Regular', 1:'Chaotic', 2:'Hyperchaotic'})

    # Cell 25 — Optional fresh run
    RUN_FRESH_FULL_STUDY=args.fresh
    WORKERS=args.workers
    if RUN_FRESH_FULL_STUDY:
        FRESH=STUDY.parent/'Duffing_Diverse_Long_Fresh_Reproduction'
        FRESH.mkdir(parents=True,exist_ok=True)
        for source in STUDY.glob('*.py'):shutil.copy2(source,FRESH/source.name)
        for filename in ['protocol.json','study_plan.json']:
            shutil.copy2(STUDY/filename,FRESH/filename)
        # The numerical calibration bank is not part of any new training/test cohort.
        for directory in ['validation','legacy_baseline']:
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
        print('Fresh reproduction disabled. The saved study and its default replay are complete.')

    # Cell 26 — reusable prediction helper; demonstration uses an existing heldout case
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
    print('Study replay finished; all displayed scores originate from measured saved predictions.')

if __name__ == "__main__":
    main()
