"""Execute portable notebook QA after all fits/analyses, then await review."""
from pathlib import Path
import os,sys,time,subprocess,json,zipfile
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parents[1]/'output';RESULTS=OUT/'Duffing_Diverse_Long_Study_Results.zip'
def run(script,*args):
    print('ASSEMBLY START',script,flush=True)
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,env=os.environ.copy(),check=True)
    print('ASSEMBLY DONE',script,flush=True)
def main():
    while not (ROOT/'analysis_complete.json').exists():time.sleep(10)
    run('study_report.py');run('build_notebook.py')
    compact=(OUT/'Duffing_Diverse_Long_Study/OPTIMIZER_STATE_SCOPE.md').exists()
    run('release.py','--final',*(['--compact-completed-optimizer-states'] if compact else []))
    if RESULTS.stat().st_size>490000000 and not compact:
        compact=True;run('release.py','--final','--compact-completed-optimizer-states')
    run('portable_qa.py')
    run('release.py','--final',*(['--compact-completed-optimizer-states'] if compact else []))
    if RESULTS.stat().st_size>499000000:raise RuntimeError('Results archive still exceeds the intended transfer size; retain all data/weights and choose another explicit split.')
    for archive in [OUT/'Duffing_Diverse_Long_Main_Data.zip',RESULTS]:
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise RuntimeError('Archive CRC failed: '+archive.name)
    from generate_dataset import atomic_json
    atomic_json(ROOT/'ready_for_review.json',dict(analysis_and_portable_execution_passed=True,archive_crc_passed=True,compact_redundant_optimizers=compact,
        files=[dict(filename=f.name,bytes=f.stat().st_size) for f in [OUT/'Duffing_Diverse_Long_Executed.ipynb',OUT/'Duffing_Diverse_Long_Main_Data.zip',RESULTS]],
        publication_or_upload_not_performed_by_this_script=True))
    print('DELIVERABLES READY FOR SCIENTIFIC AND VISUAL REVIEW',flush=True)
if __name__=='__main__':main()
