"""Wait for validation freeze, then execute the fixed heldout/report sequence."""
from pathlib import Path
import os,sys,time,subprocess,json
ROOT=Path(__file__).resolve().parent
def main():
    while not (ROOT/'selection_frozen.json').exists():time.sleep(10)
    print('Validation freeze observed; starting fixed heldout evaluation.',flush=True)
    for filename in ['evaluate_study.py','uncertainty_and_damping.py','benchmark.py','study_report.py']:
        if filename=='benchmark.py':
            code="import interpretation as i; from generate_dataset import atomic_json; i.lyapunov_timescales(); i.feature_importance(); atomic_json(i.OUT/'complete.json',dict(phase_and_feature_analyses_complete=True,no_test_tuning=True))"
            subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True,env=os.environ.copy())
        print('START',filename,flush=True);subprocess.run([sys.executable,str(ROOT/filename)],cwd=ROOT,check=True,env=os.environ.copy());print('DONE',filename,flush=True)
    from generate_dataset import atomic_json
    atomic_json(ROOT/'analysis_complete.json',dict(all_fixed_analyses_complete=True,heldout_used_for_selection=False));print('ALL FIXED ANALYSES COMPLETE',flush=True)
if __name__=='__main__':main()
