"""Persist the complete dataset and compact QR evidence; add results at finish."""
from pathlib import Path
import os,shutil,json,hashlib,zipfile,sys
import numpy as np
import protocol as p
ROOT=p.ROOT;OUT=Path(os.environ.get('DUFFING_RELEASE_OUT',ROOT.parents[1]/'output'));DEST=OUT/'Duffing_Diverse_Long_Study';ZIP=OUT/'Duffing_Diverse_Long_Study_Results.zip';MAIN_ZIP=OUT/'Duffing_Diverse_Long_Main_Data.zip'
def copy(path,relative):
    target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True)
    if Path(path).resolve()!=target.resolve():shutil.copy2(path,target)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main(final=False,compact_optimizers=False):
    DEST.mkdir(parents=True,exist_ok=True)
    for file in (DEST/'runtime_checks/locks').glob('*.lock'):file.unlink()
    for file in DEST.glob('*library*'):
        if file.is_file():file.unlink()
    if final:(DEST/'TRAINING_IN_PROGRESS.md').unlink(missing_ok=True)
    else:(DEST/'TRAINING_IN_PROGRESS.md').write_text('# Dataset complete; training in progress\n\nThe 12,288-case numerical dataset and its audits are committed. Model comparisons and the executed final notebook are still being prepared. Do not use this interim version as final paper results.\n')
    for file in ROOT.glob('*.py'):copy(file,file.name)
    for file in ROOT.glob('*.json'):
        if 'library' not in file.name and file.name!='ready_for_review.json':copy(file,file.name)
    for file in ROOT.glob('*.csv'):copy(file,file.name)
    for pattern in ['*.md','requirements*.txt']:
        for file in ROOT.glob(pattern):copy(file,file.name)
    for file in ROOT.glob('*.log'):
        if 'library' not in file.name:copy(file,Path('execution_logs')/file.name)
    allowed=['validation','reviewer_comments','legacy_baseline','fits','classical','evaluation','interpretation','diagnostics','paper','figures','runtime_checks']
    primary=json.loads((ROOT/'selection_frozen.json').read_text())['experiment'] if (ROOT/'selection_frozen.json').exists() else None
    if compact_optimizers and not final:raise RuntimeError('Never compact optimizer states from an in-progress run.')
    for folder in allowed:
        if not (ROOT/folder).exists():continue
        for file in (ROOT/folder).rglob('*'):
            if not file.is_file() or '__pycache__' in file.parts or file.name.endswith('.tmp'):continue
            if file.suffix=='.lock':continue
            if compact_optimizers and folder=='fits' and file.name=='last.pt' and file.relative_to(ROOT/'fits').parts[0]!=primary:
                (DEST/file.relative_to(ROOT)).unlink(missing_ok=True);continue
            if folder=='validation' and '/physics_' in '/'+str(file):
                if file.name not in ['record.json','plan.json']:continue
            copy(file,file.relative_to(ROOT))
    for name in ['complete.json','progress.json','attempt_records.json','attempt_audit.csv']:
        if (ROOT/'dataset'/name).exists():copy(ROOT/'dataset'/name,Path('dataset')/name)
    mapping=[]
    for block in p.family_blocks():
        folder=ROOT/'dataset/blocks'/block['block_id']
        for name in ['complete.json','accepted.npz','attempt_records.json']:copy(folder/name,Path('dataset/blocks')/block['block_id']/name)
        audit=DEST/'dataset/numerical_evidence'/f'{block["block_id"]}.npz';audit.parent.mkdir(parents=True,exist_ok=True)
        if audit.exists():continue
        arrays={};metadata=[]
        for record in json.loads((folder/'attempt_records.json').read_text()):
            for tag in ['primary','verification']:
                source=folder/'attempts'/record['sample_id']/f'{tag}.npz'
                if not source.exists():continue
                key=f'a{record["attempt_number"]:04d}_{tag}'
                with np.load(source,allow_pickle=False) as z:
                    for field in ['x','q','block_logs']:arrays[key+'_'+field]=z[field]
                    metadata.append(dict(sample_id=record['sample_id'],pass_name=tag,array_prefix=key,checkpoint_meta=json.loads(str(z['meta_json']))))
        arrays['pass_index_json']=np.array(json.dumps(metadata,separators=(',',':')))
        with audit.open('wb') as file:np.savez_compressed(file,**arrays)
    if (ROOT/'prepared').exists():
        for file in (ROOT/'prepared').glob('*'):
            if file.is_file() and file.suffix in ['.json','.csv','.npz']:copy(file,Path('prepared')/file.name)
    scope=dict(study_id='duffing_diverse_long_windows_20261112',status='complete' if final else 'dataset_complete_training_in_progress',
        accepted_main=10240,accepted_unseen=2048,accepted_total=12288,parameter_family_blocks=448,
        observations='Float32 3000x4 states in 448 accepted block NPZs. Nested 500/1500 views share each endpoint. Exact 18-feature vectors for all lengths and float64 verified spectra are included.',
        companion='The 10,240 main-data observations and part of the shared compact numerical evidence are in Duffing_Diverse_Long_Main_Data.zip. Extract both ZIPs into the same directory; their common study folder contains the complete study. All OOD observations and the remaining evidence are in the study-results ZIP.',
        evidence='All 18,807 attempts, numerical outcomes, QR log blocks, final tangent/state checkpoints without redundant observed tails, and full metadata are retained.',
        omitted='Intermediate per-attempt backup files and duplicate raw tails. Full dense integration histories are not stored. Raw replay arrays can be reconstructed from the accepted block data.',
        root_source_hashes={file.name:digest(file) for file in ROOT.glob('*.py')},no_rossler=True)
    if compact_optimizers:
        scope['optimizer_state_scope']='All validation-selected best weights, histories and completed-run identities are included. Full last optimizer/scheduler/RNG states are retained for the three hybrid-primary seeds. Redundant last states from other completed fits are omitted to keep the results archive within the file-size limit; completed fits still reuse their best weights and completion records.'
        (DEST/'OPTIMIZER_STATE_SCOPE.md').write_text('# Completed optimizer checkpoint scope\n\n'+scope['optimizer_state_scope']+'\n\nFresh and incomplete training runs created by the code save resumable last states normally. This completed-study archive does not claim to contain every nonprimary optimizer tensor. No observed data, numerical evidence, model best weights, training histories or evaluation results are omitted by this compression option.\n')
    else:(DEST/'OPTIMIZER_STATE_SCOPE.md').unlink(missing_ok=True)
    (DEST/'ARCHIVE_SCOPE.json').write_text(json.dumps(scope,indent=2))
    main_files=[Path('dataset/blocks')/block['block_id']/'accepted.npz' for block in p.family_blocks() if block['domain']=='main']
    main_manifest={str(relative):digest(DEST/relative) for relative in main_files};shared={};shared_bytes=0
    if final:
        # Move a deterministic portion of evidence between the two companion
        # archives, without dropping any observations, evidence or model results.
        for file in sorted((DEST/'dataset/numerical_evidence').glob('main*.npz')):
            if shared_bytes+file.stat().st_size>32000000:continue
            shared[str(file.relative_to(DEST))]=digest(file);shared_bytes+=file.stat().st_size
    main_info=dict(main_rows=10240,main_blocks=256,files=main_manifest,shared_evidence_files=shared)
    (DEST/'MAIN_DATA_MANIFEST.json').write_text(json.dumps(main_info,indent=2))
    (DEST/'COMPANION_EVIDENCE_MANIFEST.json').write_text(json.dumps(dict(files=shared,uncompressed_npz_bytes=shared_bytes,scope='Shared numerical evidence carried in the main-data companion ZIP; no array content changed.'),indent=2))
    rebuild=not MAIN_ZIP.exists()
    if MAIN_ZIP.exists():
        with zipfile.ZipFile(MAIN_ZIP) as archive:
            existing=json.loads(archive.read(str(Path(DEST.name)/'MAIN_DATA_MANIFEST.json')))
        if existing['files']!=main_manifest:raise RuntimeError('Existing companion main-data ZIP belongs to different data; use a fresh DUFFING_RELEASE_OUT.')
        rebuild=existing.get('shared_evidence_files',{})!=shared
    if rebuild:
        temporary=MAIN_ZIP.with_name(MAIN_ZIP.name+'.tmp')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
            for relative in list(main_manifest)+list(shared):archive.write(DEST/relative,Path(DEST.name)/relative)
            for name in ['protocol.json','MAIN_DATA_MANIFEST.json','COMPANION_EVIDENCE_MANIFEST.json']:archive.write(DEST/name,Path(DEST.name)/name)
        os.replace(temporary,MAIN_ZIP)
    (DEST/'COMPANION_DATA.json').write_text(json.dumps(dict(filename=MAIN_ZIP.name,bytes=MAIN_ZIP.stat().st_size,sha256=digest(MAIN_ZIP),main_rows=10240,extract_into_same_parent_directory=True),indent=2))
    files={str(file.relative_to(DEST)):digest(file) for file in DEST.rglob('*') if file.is_file() and file.name!='FILE_SHA256.json' and file.suffix!='.ipynb' and '__pycache__' not in file.parts and 'runtime_checks' not in file.parts}
    (DEST/'FILE_SHA256.json').write_text(json.dumps(files,indent=2))
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for relative in files:
            if relative not in main_manifest and relative not in shared:archive.write(DEST/relative,Path(DEST.name)/relative)
        archive.write(DEST/'FILE_SHA256.json',Path(DEST.name)/'FILE_SHA256.json')
        for file in DEST.rglob('*.ipynb'):archive.write(file,Path(DEST.name)/file.relative_to(DEST))
        if (DEST/'runtime_checks').exists():
            for file in (DEST/'runtime_checks').rglob('*'):
                if file.is_file():archive.write(file,Path(DEST.name)/file.relative_to(DEST))
    print(json.dumps(dict(zip=str(ZIP),bytes=ZIP.stat().st_size,main_data_zip=str(MAIN_ZIP),main_data_bytes=MAIN_ZIP.stat().st_size,files=len(files),final=final),indent=2),flush=True)
if __name__=='__main__':main('--final' in sys.argv,'--compact-completed-optimizer-states' in sys.argv)
