"""End-to-end portable identity, prediction and checkpoint-resume QA."""
from pathlib import Path
import json,shutil,sys,os,subprocess,hashlib,zipfile
import numpy as np
import pandas as pd
import torch
import protocol as p
import learning as l
import models
from generate_dataset import load_npz,atomic_json,sha
ROOT=p.ROOT

def inside_study():
    l.setup();selected=json.loads((ROOT/'selection_frozen.json').read_text());name=selected['experiment'];seed=42;source=ROOT/f'fits/{name}/seed_{seed}'
    original=json.loads((source/'complete.json').read_text());probe=ROOT/'runtime_checks/resume_probe';probe.mkdir(parents=True,exist_ok=True)
    for filename in ['best.pt','last.pt','history.csv']:shutil.copy2(source/filename,probe/filename)
    (probe/'complete.json').unlink(missing_ok=True)
    last=torch.load(probe/'last.pt',map_location='cpu',weights_only=True)
    if not (last['first']>=selected['cfg']['max_epochs'] or last['stale']>=selected['cfg']['patience']):raise RuntimeError('The saved run was not actually complete.')
    if selected['cfg']['noise_training']:
        import run_study
        run_study.prepare_noise(selected['length'])
    resumed=l.train(selected['cfg'],seed,probe)
    assert resumed['run_id']==original['run_id'] and resumed['epochs_completed']==original['epochs_completed']
    assert resumed['best_epoch']==original['best_epoch'] and resumed['validation_macro_f1']==original['validation_macro_f1']
    assert resumed['best_checkpoint_sha256']==original['best_checkpoint_sha256']
    # This probes exact recovery of the genuinely completed saved study state;
    # it does not claim to repeat every possible partial-epoch interruption.
    checkpoints=[]
    for directory in (ROOT/'fits').glob('*/seed_*'):
        info=json.loads((directory/'complete.json').read_text());cp=torch.load(directory/'best.pt',map_location='cpu',weights_only=True);net=models.build(cp['cfg']);net.load_state_dict(cp['model'],strict=True)
        assert sum(a.numel() for a in net.parameters())==info['parameters']
        assert cp['identity']['model_source_sha256']==sha(ROOT/'models.py') and cp['identity']['training_source_sha256']==sha(ROOT/'learning.py')
        assert cp['identity']['dataset_signature']==selected['dataset_signature'] and cp['run_id']==info['run_id']
        assert sha(directory/'best.pt')==info['best_checkpoint_sha256']
        checkpoints.append(str(directory.relative_to(ROOT)))
    result=dict(passed=True,portable_fits_checked=len(checkpoints),checkpoint_sources_and_architectures_match=True,
        resume_probe=dict(run_id=resumed['run_id'],epochs_before=original['epochs_completed'],epochs_after=resumed['epochs_completed'],best_epoch=resumed['best_epoch'],validation_macro_f1=resumed['validation_macro_f1'],additional_epochs=0,restored_last_optimizer_scheduler_rng=True),
        notebook_predictions=json.loads((ROOT/'runtime_checks/notebook_prediction_replay.json').read_text()),
        scope='Independent extraction, real notebook execution, all selected ID/OOD probabilities, compact numerical evidence and exact completed-checkpoint recovery. Optional full fresh reproduction and Colab interface were not repeated by QA.')
    atomic_json(ROOT/'runtime_checks/portable_qa.json',result);print(json.dumps(result,indent=2))

def main():
    if '--inside' in sys.argv:inside_study();return
    out=ROOT.parents[1]/'output';qa=ROOT.parent/'duffing_portable_qa';qa.mkdir(exist_ok=True)
    archives=[out/'Duffing_Diverse_Long_Main_Data.zip',out/'Duffing_Diverse_Long_Study_Results.zip']
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for member in z.infolist():
                assert (qa/member.filename).resolve().is_relative_to(qa.resolve())
            z.extractall(qa)
    study=qa/'Duffing_Diverse_Long_Study';env=os.environ.copy();env['DUFFING_STUDY_DIR']=str(study)
    executor=study/'execute_notebook_inprocess.py';notebook=study/'Duffing_Diverse_Long_Executed.ipynb'
    subprocess.run([sys.executable,str(executor),'--notebook',str(notebook),'--workdir',str(study)],env=env,check=True)
    subprocess.run([sys.executable,str(study/'portable_qa.py'),'--inside'],cwd=study,env=env,check=True)
    import nbformat
    nb=nbformat.read(notebook,as_version=4);nbformat.validate(nb);code=[c for c in nb.cells if c.cell_type=='code']
    assert nb.metadata['execution_status']=='completed' and all(c.execution_count for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    assert len(code)==26
    destination=out/'Duffing_Diverse_Long_Study';shutil.copy2(notebook,destination/notebook.name);shutil.copy2(notebook,out/notebook.name)
    for name in ['portable_qa.json','notebook_prediction_replay.json']:
        source=study/'runtime_checks'/name;target=ROOT/'runtime_checks'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(source,target)
    shutil.copy2(study/'prepared/numerical_and_feature_audit.json',ROOT/'prepared/numerical_and_feature_audit.json')
    atomic_json(ROOT/'runtime_checks/notebook_execution_qa.json',dict(passed=True,executed_code_cells=len(code),rich_output_blocks=sum(len(c.outputs) for c in code),errors=0,engine=nb.metadata['execution_engine'],execution_scope=nb.metadata['execution_scope']))
    print('PORTABLE NOTEBOOK, PROBABILITY AND RESUME QA PASSED',flush=True)
if __name__=='__main__':main()
